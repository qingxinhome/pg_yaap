#include "postgres.h"

#include "access/parallel.h"
#include "access/relation.h"
#include "access/table.h"
#include "access/transam.h"
#include "access/xact.h"
#include "catalog/pg_am_d.h"
#include "catalog/pg_index.h"
#include "catalog/pg_type_d.h"
#include "commands/explain.h"
#include "commands/explain_format.h"
#include "commands/explain_state.h"
#include "executor/executor.h"
#include "executor/instrument.h"
#include "executor/tstoreReceiver.h"
#include "utils/tuplestore.h"
#include "jit/jit.h"
#include "lib/stringinfo.h"
#include "miscadmin.h"
#include "nodes/extensible.h"
#include "nodes/makefuncs.h"
#include "nodes/nodeFuncs.h"
#include "nodes/params.h"
#include "nodes/primnodes.h"
#include "nodes/readfuncs.h"
#include "optimizer/clauses.h"
#include "optimizer/optimizer.h"
#include "optimizer/planner.h"
#include "parser/parsetree.h"
#include "parser/scansup.h"
#include "storage/bufmgr.h"
#include "storage/dsm_registry.h"
#include "storage/ipc.h"
#include "storage/lwlock.h"
#include "tcop/utility.h"
#include "utils/builtins.h"
#include "utils/guc.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
#include "utils/rel.h"
#include "utils/resowner.h"
#include "utils/snapmgr.h"
#include "utils/syscache.h"

#include <stdlib.h>
#include <string.h>

#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_yaap_guc.h"
#include "postgres/host_adapter_init.h"
#include "execute.h"
#include "optimizer_registry.h"
#include "state.h"

PG_MODULE_MAGIC;

static planner_hook_type prev_planner_hook = NULL;
static ProcessUtility_hook_type prev_ProcessUtility = NULL;
static ExplainOneQuery_hook_type prev_ExplainOneQuery = NULL;
static ExecutorStart_hook_type prev_ExecutorStart = NULL;
static ExecutorRun_hook_type prev_ExecutorRun = NULL;
static ExecutorFinish_hook_type prev_ExecutorFinish = NULL;
static ExecutorEnd_hook_type prev_ExecutorEnd = NULL;

static int
pg_yaap_forced_jit_flags(void)
{
	return PGJIT_PERFORM | PGJIT_EXPR | PGJIT_DEFORM | PGJIT_OPT3 | PGJIT_INLINE;
}

static int pg_yaap_utility_nesting = 0;
static int pg_yaap_explain_nesting = -1;
static int pg_yaap_executor_nesting = 0;

static void
pg_yaap_xact_callback(XactEvent event, void *arg)
{
	(void) arg;
	if (event == XACT_EVENT_ABORT || event == XACT_EVENT_PARALLEL_ABORT)
	{
		pg_yaap_utility_nesting = 0;
		pg_yaap_explain_nesting = -1;
		pg_yaap_executor_nesting = 0;
	}
}

static PlannedStmt *pg_yaap_planner_hook(PG_YAAP_PLANNER_HOOK_PARAMS);
static void pg_yaap_ExplainOneQuery(Query *query,
									int cursorOptions,
									IntoClause *into,
									ExplainState *es,
									const char *queryString,
									ParamListInfo params,
									QueryEnvironment *queryEnv);
static void pg_yaap_ExecutorStart(QueryDesc *queryDesc, int eflags);
static void pg_yaap_ExecutorRun(QueryDesc *queryDesc, ScanDirection direction, uint64 count);
static void pg_yaap_ExecutorFinish(QueryDesc *queryDesc);
static void pg_yaap_ExecutorEnd(QueryDesc *queryDesc);
static PlannedStmt *pg_yaap_build_plannedstmt(Query *parse, uint64 plan_id);
static void pg_yaap_ProcessUtility(PlannedStmt *pstmt,
									  const char *queryString,
									  bool readOnlyTree,
									  ProcessUtilityContext context,
									  ParamListInfo params,
									  QueryEnvironment *queryEnv,
									  DestReceiver *dest,
									  QueryCompletion *qc);

typedef struct YaapPlanTagNode
{
	ExtensibleNode	ext;
	uint64			plan_id;
} YaapPlanTagNode;

static void
yaap_plan_tag_copy(ExtensibleNode *newnode, const ExtensibleNode *oldnode)
{
	YaapPlanTagNode *dst = (YaapPlanTagNode *) newnode;
	const YaapPlanTagNode *src = (const YaapPlanTagNode *) oldnode;

	dst->plan_id = src->plan_id;
	pg_yaap_retain_optimizer_plan_id(dst->plan_id, CurrentMemoryContext);
}

static bool
yaap_plan_tag_equal(const ExtensibleNode *a, const ExtensibleNode *b)
{
	const YaapPlanTagNode *na = (const YaapPlanTagNode *) a;
	const YaapPlanTagNode *nb = (const YaapPlanTagNode *) b;

	return na->plan_id == nb->plan_id;
}

static void
yaap_plan_tag_out(StringInfo str, const ExtensibleNode *node)
{
	const YaapPlanTagNode *n = (const YaapPlanTagNode *) node;

	appendStringInfo(str, " :plan_id " UINT64_FORMAT, n->plan_id);
}

static void
yaap_plan_tag_read(ExtensibleNode *node)
{
	YaapPlanTagNode *n = (YaapPlanTagNode *) node;
	const char *token;
	int			length;

	token = pg_strtok(&length);
	if (token != NULL && length == 8 && strncmp(token, ":plan_id", 8) == 0)
	{
		token = pg_strtok(&length);
		if (token != NULL && length > 0)
		{
			char	buf[32];
			int		copy_len = length < (int) sizeof(buf) - 1 ? length : (int) sizeof(buf) - 1;

			memcpy(buf, token, copy_len);
			buf[copy_len] = '\0';
			n->plan_id = (uint64) strtoull(buf, NULL, 10);
			if (pg_yaap_lookup_optimizer_plan_by_id(n->plan_id) != NULL)
				pg_yaap_retain_optimizer_plan_id(n->plan_id, CurrentMemoryContext);
			return;
		}
	}
	n->plan_id = 0;
}

static const ExtensibleNodeMethods yaap_plan_tag_methods = {
	.extnodename = "YaapPlanTag",
	.node_size = sizeof(YaapPlanTagNode),
	.nodeCopy = yaap_plan_tag_copy,
	.nodeEqual = yaap_plan_tag_equal,
	.nodeOut = yaap_plan_tag_out,
	.nodeRead = yaap_plan_tag_read,
};

typedef struct YaapScanState
{
	CustomScanState css;
	Tuplestorestate *store;
	TupleTableSlot *slot;
	char *explain_analyze_stats;
	QueryDesc *active_query_desc;
	PgYaapQueryState *active_yaap_state;
	bool allow_standard_exec;
	bool store_materialized;
} YaapScanState;

static const CustomExecMethods yaap_plan_exec_methods;

static Node *
yaap_create_custom_scan_state(CustomScan *cscan)
{
	YaapScanState *state = (YaapScanState *) newNode(sizeof(YaapScanState), T_CustomScanState);

	(void) cscan;
	state->css.methods = &yaap_plan_exec_methods;
	return (Node *) state;
}

static const CustomScanMethods yaap_plan_scan_methods = {
	.CustomName = "YaapPlan",
	.CreateCustomScanState = yaap_create_custom_scan_state,
};

static void
yaap_plan_begin_custom_scan(CustomScanState *node, EState *estate, int eflags)
{
	(void) node;
	(void) estate;
	(void) eflags;
}

static TupleTableSlot *
yaap_plan_exec_custom_scan(CustomScanState *node)
{
	YaapScanState *scan = (YaapScanState *) node;
	QueryDesc  *queryDesc;
	PgYaapQueryState *state;

	if (scan == NULL || !scan->allow_standard_exec ||
		scan->active_query_desc == NULL || scan->active_yaap_state == NULL)
	{
		ereport(ERROR, (errmsg("pg_yaap: optimizer plan reached standard executor without YAAP hook")));
		return NULL;
	}

	queryDesc = scan->active_query_desc;
	state = scan->active_yaap_state;

	if (!scan->store_materialized)
	{
		MemoryContext oldcontext = MemoryContextSwitchTo(queryDesc->estate->es_query_cxt);
		DestReceiver *saved_dest = queryDesc->dest;
		DestReceiver *store_receiver;

		if (scan->store == NULL)
			scan->store = tuplestore_begin_heap(false, false, work_mem);
		store_receiver = CreateTuplestoreDestReceiver();
		SetTuplestoreDestReceiverParams(store_receiver,
										scan->store,
										queryDesc->estate->es_query_cxt,
										false,
										NULL,
										NULL);
		queryDesc->dest = store_receiver;
		PG_TRY();
		{
			const char *stats;

			if (!pg_yaap_execute_query(queryDesc, state, ForwardScanDirection, 0))
				ereport(ERROR, (errmsg("pg_yaap: pipeline execution failed")));
			stats = pg_yaap_get_explain_stats(state);
			if (stats != NULL && scan->explain_analyze_stats == NULL)
				scan->explain_analyze_stats =
					MemoryContextStrdup(queryDesc->estate->es_query_cxt, stats);
			scan->store_materialized = true;
		}
		PG_CATCH();
		{
			queryDesc->dest = saved_dest;
			store_receiver->rDestroy(store_receiver);
			MemoryContextSwitchTo(oldcontext);
			PG_RE_THROW();
		}
		PG_END_TRY();
		queryDesc->dest = saved_dest;
		store_receiver->rDestroy(store_receiver);
		MemoryContextSwitchTo(oldcontext);
	}

	if (scan->slot == NULL)
	{
		MemoryContext oldcontext = MemoryContextSwitchTo(queryDesc->estate->es_query_cxt);

		scan->slot = MakeSingleTupleTableSlot(queryDesc->tupDesc, &TTSOpsMinimalTuple);
		MemoryContextSwitchTo(oldcontext);
	}

	CHECK_FOR_INTERRUPTS();
	ExecClearTuple(scan->slot);
	if (scan->store != NULL &&
		tuplestore_gettupleslot(scan->store, true, false, scan->slot))
		return scan->slot;

	return NULL;
}

static void
yaap_plan_end_custom_scan(CustomScanState *node)
{
	YaapScanState *scan = (YaapScanState *) node;

	if (scan->slot != NULL)
		ExecDropSingleTupleTableSlot(scan->slot);
	if (scan->store != NULL)
		tuplestore_end(scan->store);
	if (scan->explain_analyze_stats != NULL)
	{
		pfree(scan->explain_analyze_stats);
		scan->explain_analyze_stats = NULL;
	}
}

static void
yaap_plan_rescan_custom_scan(CustomScanState *node)
{
	(void) node;
	ereport(ERROR,
			(errmsg("pg_yaap: optimizer plan reached standard executor without YAAP hook")));
}


static void
pg_yaap_explain_optimizer_properties(void *optimizer_bundle, ExplainState *es)
{
	ExplainPropertyText("Planner", "YAAP optimizer", es);
	pg_yaap_explain_jit_properties(es);
	if (optimizer_bundle != NULL)
	{
		char *plan_text = pg_yaap_describe_optimizer_plan(optimizer_bundle);

		ExplainPropertyText("YAAP Physical Plan",
							plan_text != NULL ? plan_text : "<null>",
							es);
		if (plan_text != NULL)
			pfree(plan_text);
	}
}

static void
yaap_plan_explain_custom_scan(CustomScanState *node, List *ancestors, ExplainState *es)
{
	CustomScan *cscan;
	ExtensibleNode *ext;
	void	   *optimizer_bundle = NULL;

	(void) ancestors;
	if (node == NULL || es == NULL || node->ss.ps.plan == NULL ||
		!IsA(node->ss.ps.plan, CustomScan))
		return;

	cscan = (CustomScan *) node->ss.ps.plan;
	if (list_length(cscan->custom_private) == 1)
	{
		ext = (ExtensibleNode *) linitial(cscan->custom_private);
		if (ext != NULL && IsA(ext, ExtensibleNode) &&
			ext->extnodename != NULL &&
			strcmp(ext->extnodename, "YaapPlanTag") == 0)
		{
			optimizer_bundle = pg_yaap_lookup_optimizer_plan_by_id(
				((const YaapPlanTagNode *) ext)->plan_id);
		}
	}

	pg_yaap_explain_optimizer_properties(optimizer_bundle, es);
	if (es->analyze && ((YaapScanState *) node)->explain_analyze_stats != NULL)
		ExplainPropertyText("YAAP Execution Stats",
							((YaapScanState *) node)->explain_analyze_stats,
							es);
}

static const CustomExecMethods yaap_plan_exec_methods = {
	.CustomName = "YaapPlan",
	.BeginCustomScan = yaap_plan_begin_custom_scan,
	.ExecCustomScan = yaap_plan_exec_custom_scan,
	.EndCustomScan = yaap_plan_end_custom_scan,
	.ReScanCustomScan = yaap_plan_rescan_custom_scan,
	.ExplainCustomScan = yaap_plan_explain_custom_scan,
};

uint64
pg_yaap_extract_plan_id(const PlannedStmt *stmt)
{
	CustomScan *cscan;
	ExtensibleNode *ext;

	if (stmt == NULL || stmt->planTree == NULL || !IsA(stmt->planTree, CustomScan))
		return 0;
	cscan = (CustomScan *) stmt->planTree;
	if (cscan->methods != &yaap_plan_scan_methods ||
		list_length(cscan->custom_private) != 1)
		return 0;
	ext = (ExtensibleNode *) linitial(cscan->custom_private);
	if (ext == NULL || !IsA(ext, ExtensibleNode) ||
		ext->extnodename == NULL ||
		strcmp(ext->extnodename, "YaapPlanTag") != 0)
		return 0;
	return ((const YaapPlanTagNode *) ext)->plan_id;
}



void _PG_init(void);
void _PG_fini(void);

static const char *
pg_yaap_plan_node_name(Plan *plan)
{
	if (plan == NULL)
		return "NULL";
	if (IsA(plan, Gather))
		return "Gather";
	if (IsA(plan, GatherMerge))
		return "GatherMerge";
	if (IsA(plan, Agg))
		return "Agg";
	if (IsA(plan, Sort))
		return "Sort";
	if (IsA(plan, Limit))
		return "Limit";
	if (IsA(plan, SeqScan))
		return "SeqScan";
	if (IsA(plan, HashJoin))
		return "HashJoin";
	if (IsA(plan, MergeJoin))
		return "MergeJoin";
	if (IsA(plan, NestLoop))
		return "NestLoop";
	if (IsA(plan, SubqueryScan))
		return "SubqueryScan";
	if (IsA(plan, Material))
		return "Material";
	if (IsA(plan, Hash))
		return "Hash";
	if (IsA(plan, CustomScan))
		return "CustomScan";
	return "Other";
}

static bool
pg_yaap_has_unsupported_cursor_options(int cursorOptions)
{
	return (cursorOptions & (CURSOR_OPT_SCROLL | CURSOR_OPT_NO_SCROLL |
							  CURSOR_OPT_INSENSITIVE | CURSOR_OPT_ASENSITIVE |
							  CURSOR_OPT_HOLD | CURSOR_OPT_BINARY |
							  CURSOR_OPT_FAST_PLAN)) != 0;
}

static bool
pg_yaap_is_simple_table_free_query(const Query *parse)
{
	if (parse == NULL || parse->commandType != CMD_SELECT)
		return false;
	if (parse->rtable != NIL)
		return false;
	if (parse->hasAggs ||
		parse->hasWindowFuncs ||
		parse->hasTargetSRFs ||
		parse->hasSubLinks ||
		parse->cteList != NIL ||
		(parse->jointree != NULL &&
		 (parse->jointree->fromlist != NIL || parse->jointree->quals != NULL)) ||
		parse->groupClause != NIL ||
		parse->groupingSets != NIL ||
		parse->havingQual != NULL ||
		parse->windowClause != NIL ||
		parse->distinctClause != NIL ||
		parse->sortClause != NIL ||
		parse->limitOffset != NULL ||
		parse->limitCount != NULL ||
		parse->setOperations != NULL)
		return false;
	return list_length(parse->targetList) == 1;
}

#define YAAP_AUTO_ROUTING_MAX_POINT_SORT_ROWS INT64CONST(1000)
#define YAAP_INLINE_VISITED_CTES 16
#define YAAP_INLINE_TRACKED_USER_RELS 32

typedef struct YaapQueryScope
{
	const Query *query;
	const struct YaapQueryScope *parent;
} YaapQueryScope;

typedef struct YaapQueryTreeProfile
{
	const YaapQueryScope *current_scope;
	ParamListInfo bound_params;
	int			user_rel_refs;
	int			catalog_rel_refs;
	int			other_from_refs;
	bool		has_olap_feature;
	bool		has_pg_only_feature;
	bool		user_relids_overflow;
	Oid			user_relids[YAAP_INLINE_TRACKED_USER_RELS];
	int			num_unique_user_relids;
	const CommonTableExpr *inline_visited_ctes[YAAP_INLINE_VISITED_CTES];
	int			num_inline_visited_ctes;
	List	   *extra_visited_ctes;
} YaapQueryTreeProfile;

static bool pg_yaap_profile_query_tree_walker(Node *node, void *context);

static const Node *
pg_yaap_unwrap_int_coercion(const Node *expr)
{
	while (expr != NULL)
	{
		if (IsA(expr, RelabelType))
		{
			const RelabelType *rt = (const RelabelType *) expr;

			if (rt->resulttype == INT8OID ||
				rt->resulttype == INT4OID ||
				rt->resulttype == INT2OID)
			{
				expr = (const Node *) rt->arg;
				continue;
			}
			break;
		}
		if (IsA(expr, FuncExpr))
		{
			const FuncExpr *fe = (const FuncExpr *) expr;

			if ((fe->funcformat == COERCE_IMPLICIT_CAST ||
				 fe->funcformat == COERCE_EXPLICIT_CAST) &&
				(fe->funcresulttype == INT8OID ||
				 fe->funcresulttype == INT4OID ||
				 fe->funcresulttype == INT2OID) &&
				list_length(fe->args) == 1)
			{
				expr = (const Node *) linitial(fe->args);
				continue;
			}
			break;
		}
		break;
	}
	return expr;
}

static bool
pg_yaap_extract_int_datum(Oid typid, Datum value, int64 *out_val)
{
	switch (typid)
	{
		case INT2OID:
			*out_val = (int64) DatumGetInt16(value);
			return true;
		case INT4OID:
			*out_val = (int64) DatumGetInt32(value);
			return true;
		case INT8OID:
			*out_val = DatumGetInt64(value);
			return true;
		default:
			return false;
	}
}

static bool
pg_yaap_try_extract_limit_clause_bound(const Node *expr,
									   ParamListInfo bound_params,
									   int64 *out_val,
									   bool *out_is_null,
									   bool *out_is_unbound_param)
{
	const Node *unwrapped;
	int64		val = 0;

	if (out_val != NULL)
		*out_val = 0;
	if (out_is_null != NULL)
		*out_is_null = false;
	if (out_is_unbound_param != NULL)
		*out_is_unbound_param = false;
	if (expr == NULL)
		return false;

	unwrapped = pg_yaap_unwrap_int_coercion(expr);
	if (unwrapped == NULL)
		return false;

	if (IsA(unwrapped, Const))
	{
		const Const *c = (const Const *) unwrapped;

		if (c->constisnull)
		{
			if (out_is_null != NULL)
				*out_is_null = true;
			return false;
		}
		if (!pg_yaap_extract_int_datum(c->consttype, c->constvalue, &val) || val < 0)
			return false;
		if (out_val != NULL)
			*out_val = val;
		return true;
	}

	if (IsA(unwrapped, Param))
	{
		const Param *p = (const Param *) unwrapped;

		if (p->paramkind != PARAM_EXTERN ||
			(p->paramtype != INT2OID &&
			 p->paramtype != INT4OID &&
			 p->paramtype != INT8OID))
			return false;

		if (bound_params != NULL &&
			p->paramid >= 1 &&
			p->paramid <= bound_params->numParams)
		{
			ParamExternData workspace;
			ParamExternData *prm;

			if (bound_params->paramFetch != NULL)
				prm = bound_params->paramFetch(bound_params, p->paramid, true, &workspace);
			else
				prm = &bound_params->params[p->paramid - 1];

			if (prm != NULL &&
				OidIsValid(prm->ptype) &&
				(prm->pflags & PARAM_FLAG_CONST) != 0)
			{
				if (prm->isnull)
				{
					if (out_is_null != NULL)
						*out_is_null = true;
					return false;
				}
				if (!pg_yaap_extract_int_datum(prm->ptype, prm->value, &val) || val < 0)
					return false;
				if (out_val != NULL)
					*out_val = val;
				return true;
			}
		}

		/*
		 * Unbound external integer parameter (e.g. Generic Plan probe with
		 * boundParams == NULL, or PL/pgSQL generic paramFetch without
		 * PARAM_FLAG_CONST). Keep single-table non-OLAP ORDER BY ... LIMIT $n
		 * on PostgreSQL during generic planning so YAAP's synthetic
		 * total_cost = 1.0 never hijacks custom IndexScan plans on run 6+,
		 * while large custom bounds (> 1000) still stay on YAAP because the
		 * generic PG sort cost exceeds custom YAAP cost 1.0.
		 */
		if (out_is_unbound_param != NULL)
			*out_is_unbound_param = true;
		return true;
	}

	return false;
}

static bool
pg_yaap_query_has_small_bounded_sort(const Query *q, ParamListInfo bound_params)
{
	int64		limit_val = 0;
	int64		offset_val = 0;
	bool		offset_is_null = false;

	if (q == NULL || q->sortClause == NIL)
		return true;
	if (q->limitOption == LIMIT_OPTION_WITH_TIES || q->limitCount == NULL)
		return false;
	if (!pg_yaap_try_extract_limit_clause_bound(q->limitCount,
												bound_params,
												&limit_val,
												NULL,
												NULL))
		return false;
	if (limit_val > YAAP_AUTO_ROUTING_MAX_POINT_SORT_ROWS)
		return false;

	if (q->limitOffset != NULL)
	{
		if (!pg_yaap_try_extract_limit_clause_bound(q->limitOffset,
													bound_params,
													&offset_val,
													&offset_is_null,
													NULL))
		{
			if (!offset_is_null)
				return false;
			offset_val = 0;
		}
		if (offset_val > YAAP_AUTO_ROUTING_MAX_POINT_SORT_ROWS ||
			limit_val + offset_val > YAAP_AUTO_ROUTING_MAX_POINT_SORT_ROWS)
			return false;
	}
	return true;
}

static bool
pg_yaap_mark_cte_visited(YaapQueryTreeProfile *profile, const CommonTableExpr *cte)
{
	int			i;

	for (i = 0; i < profile->num_inline_visited_ctes; i++)
	{
		if (profile->inline_visited_ctes[i] == cte)
			return true;
	}
	if (profile->extra_visited_ctes != NIL &&
		list_member_ptr(profile->extra_visited_ctes, cte))
		return true;

	if (profile->num_inline_visited_ctes < YAAP_INLINE_VISITED_CTES)
		profile->inline_visited_ctes[profile->num_inline_visited_ctes++] = cte;
	else
		profile->extra_visited_ctes = lappend(profile->extra_visited_ctes,
											  unconstify(CommonTableExpr *, cte));
	return false;
}

static const CommonTableExpr *
pg_yaap_resolve_cte(const YaapQueryScope *start_scope,
					const char *ctename,
					Index ctelevelsup,
					const YaapQueryScope **out_defining_scope)
{
	const YaapQueryScope *scope;
	Index		lvl;

	if (out_defining_scope != NULL)
		*out_defining_scope = NULL;
	if (start_scope == NULL || ctename == NULL)
		return NULL;

	scope = start_scope;
	for (lvl = 0; lvl < ctelevelsup && scope != NULL; lvl++)
		scope = scope->parent;

	if (scope != NULL && scope->query != NULL)
	{
		ListCell   *lc;

		foreach(lc, scope->query->cteList)
		{
			const CommonTableExpr *cte = lfirst_node(CommonTableExpr, lc);

			if (cte != NULL && cte->ctename != NULL &&
				strcmp(cte->ctename, ctename) == 0)
			{
				if (out_defining_scope != NULL)
					*out_defining_scope = scope;
				return cte;
			}
		}
	}

	for (scope = start_scope; scope != NULL; scope = scope->parent)
	{
		ListCell   *lc;

		if (scope->query == NULL)
			continue;
		foreach(lc, scope->query->cteList)
		{
			const CommonTableExpr *cte = lfirst_node(CommonTableExpr, lc);

			if (cte != NULL && cte->ctename != NULL &&
				strcmp(cte->ctename, ctename) == 0)
			{
				if (out_defining_scope != NULL)
					*out_defining_scope = scope;
				return cte;
			}
		}
	}
	return NULL;
}

static bool
pg_yaap_profile_cte_ref(const RangeTblEntry *rte, YaapQueryTreeProfile *profile)
{
	const YaapQueryScope *defining_scope = NULL;
	const YaapQueryScope *saved_scope;
	const CommonTableExpr *cte;
	bool		stop;

	if (rte == NULL)
		return false;
	if (rte->self_reference)
	{
		profile->has_olap_feature = true;
		return false;
	}

	cte = pg_yaap_resolve_cte(profile->current_scope,
							  rte->ctename,
							  rte->ctelevelsup,
							  &defining_scope);
	if (cte == NULL)
		return false;

	if (cte->search_clause != NULL || cte->cycle_clause != NULL)
	{
		profile->has_pg_only_feature = true;
		return true;
	}

	if (cte->cterecursive || cte->ctematerialized == CTEMaterializeAlways)
		profile->has_olap_feature = true;

	if (pg_yaap_mark_cte_visited(profile, cte))
	{
		/* Referenced more than once along the live reachable query tree. */
		profile->has_olap_feature = true;
		return false;
	}

	if (cte->ctequery == NULL)
		return false;

	saved_scope = profile->current_scope;
	profile->current_scope = defining_scope;
	stop = pg_yaap_profile_query_tree_walker(cte->ctequery, profile);
	profile->current_scope = saved_scope;
	return stop;
}

static bool
pg_yaap_profile_query_tree_walker(Node *node, void *context)
{
	YaapQueryTreeProfile *profile = (YaapQueryTreeProfile *) context;

	if (node == NULL)
		return false;

	if (IsA(node, Query))
	{
		const Query *q = (const Query *) node;
		const YaapQueryScope *saved_scope = profile->current_scope;
		YaapQueryScope this_scope;
		bool		stop;

		if (q->commandType != CMD_SELECT ||
			q->hasModifyingCTE ||
			q->hasRowSecurity ||
			q->hasForUpdate ||
			q->rowMarks != NIL ||
			q->hasTargetSRFs)
		{
			profile->has_pg_only_feature = true;
			return true;
		}

		if (q->hasAggs ||
			q->groupClause != NIL ||
			q->groupingSets != NIL ||
			q->havingQual != NULL ||
			q->hasGroupRTE ||
			q->hasWindowFuncs ||
			q->windowClause != NIL ||
			q->distinctClause != NIL ||
			q->setOperations != NULL ||
			q->hasSubLinks)
		{
			profile->has_olap_feature = true;
		}

		if (q->jointree != NULL && list_length(q->jointree->fromlist) > 1)
			profile->has_olap_feature = true;

		if (q->sortClause != NIL &&
			!pg_yaap_query_has_small_bounded_sort(q, profile->bound_params))
			profile->has_olap_feature = true;

		this_scope.query = q;
		this_scope.parent = saved_scope;
		profile->current_scope = &this_scope;
		stop = query_tree_walker((Query *) q,
								 pg_yaap_profile_query_tree_walker,
								 context,
								 QTW_IGNORE_RANGE_TABLE |
								 QTW_IGNORE_CTE_SUBQUERIES |
								 QTW_IGNORE_JOINALIASES);
		profile->current_scope = saved_scope;
		return stop;
	}

	if (IsA(node, RangeTblRef))
	{
		const RangeTblRef *rtr = (const RangeTblRef *) node;
		const Query *cur_q = profile->current_scope != NULL ?
			profile->current_scope->query : NULL;

		if (cur_q != NULL &&
			rtr->rtindex > 0 &&
			rtr->rtindex <= list_length(cur_q->rtable))
		{
			const RangeTblEntry *rte = rt_fetch(rtr->rtindex, cur_q->rtable);

			if (rte->securityQuals != NIL || rte->security_barrier)
			{
				profile->has_pg_only_feature = true;
				return true;
			}

			switch (rte->rtekind)
			{
				case RTE_RELATION:
					if (rte->tablesample != NULL)
						profile->has_olap_feature = true;
					/*
					 * System catalogs (pg_catalog) and initdb-created
					 * information_schema base tables (e.g. sql_features) have
					 * OIDs below FirstNormalObjectId (16384). User relations
					 * (and tables created later by CREATE EXTENSION) have
					 * OIDs >= FirstNormalObjectId; avoiding syscache lookups
					 * here keeps QueryTree routing zero-overhead.
					 */
					if (rte->relid >= FirstNormalObjectId)
					{
						int			ri;
						bool		seen_rel = false;

						profile->user_rel_refs++;
						for (ri = 0; ri < profile->num_unique_user_relids; ri++)
						{
							if (profile->user_relids[ri] == rte->relid)
							{
								seen_rel = true;
								break;
							}
						}
						if (!seen_rel)
						{
							if (profile->num_unique_user_relids < YAAP_INLINE_TRACKED_USER_RELS)
								profile->user_relids[profile->num_unique_user_relids++] = rte->relid;
							else
								profile->user_relids_overflow = true;
						}
					}
					else if (OidIsValid(rte->relid))
						profile->catalog_rel_refs++;
					break;
				case RTE_SUBQUERY:
					if (rte->subquery != NULL &&
						pg_yaap_profile_query_tree_walker((Node *) rte->subquery, context))
						return true;
					break;
				case RTE_CTE:
					if (pg_yaap_profile_cte_ref(rte, profile))
						return true;
					break;
				case RTE_JOIN:
					profile->has_olap_feature = true;
					break;
				case RTE_VALUES:
					profile->other_from_refs++;
					if (rte->values_lists != NIL &&
						pg_yaap_profile_query_tree_walker((Node *) rte->values_lists, context))
						return true;
					break;
				case RTE_FUNCTION:
					profile->other_from_refs++;
					profile->has_pg_only_feature = true;
					return true;
				case RTE_TABLEFUNC:
					profile->other_from_refs++;
					profile->has_pg_only_feature = true;
					return true;
				case RTE_NAMEDTUPLESTORE:
					profile->other_from_refs++;
					profile->has_pg_only_feature = true;
					return true;
				default:
					profile->other_from_refs++;
					break;
			}
		}
		return false;
	}

	if (IsA(node, JoinExpr))
	{
		profile->has_olap_feature = true;
		return expression_tree_walker(node, pg_yaap_profile_query_tree_walker, context);
	}

	if (IsA(node, SubLink))
	{
		const SubLink *sublink = (const SubLink *) node;

		profile->has_olap_feature = true;
		if (sublink->subselect != NULL &&
			pg_yaap_profile_query_tree_walker(sublink->subselect, context))
			return true;
		if (sublink->testexpr != NULL &&
			pg_yaap_profile_query_tree_walker(sublink->testexpr, context))
			return true;
		return false;
	}

	if (IsA(node, Aggref) || IsA(node, WindowFunc) || IsA(node, GroupingFunc))
		profile->has_olap_feature = true;

	return expression_tree_walker(node, pg_yaap_profile_query_tree_walker, context);
}

#define YAAP_AUTO_ROUTING_MIN_INDEXED_OLTP_PAGES 1000
#define YAAP_OLTP_MAX_JOIN_RELS 4
#define YAAP_OLTP_MAX_TRACKED_ATTS 32

typedef struct YaapOltpRelPreds
{
	Index		rtindex;
	Oid			relid;
	AttrNumber	eq_const_atts[YAAP_OLTP_MAX_TRACKED_ATTS];
	int			num_eq_const;
	AttrNumber	lower_const_atts[YAAP_OLTP_MAX_TRACKED_ATTS];
	int			num_lower_const;
	AttrNumber	upper_const_atts[YAAP_OLTP_MAX_TRACKED_ATTS];
	int			num_upper_const;
	AttrNumber	eq_join_atts[YAAP_OLTP_MAX_TRACKED_ATTS];
	uint8		eq_join_partners[YAAP_OLTP_MAX_TRACKED_ATTS];
	int			num_eq_join;
} YaapOltpRelPreds;

static void
pg_yaap_record_att(AttrNumber *atts, int *count, AttrNumber attno)
{
	int			i;

	if (attno <= 0)
		return;
	for (i = 0; i < *count; i++)
	{
		if (atts[i] == attno)
			return;
	}
	if (*count < YAAP_OLTP_MAX_TRACKED_ATTS)
		atts[(*count)++] = attno;
}

static void
pg_yaap_record_join_att(YaapOltpRelPreds *rp, AttrNumber attno, int partner_slot)
{
	int			i;
	uint8		bit = (partner_slot >= 0 && partner_slot < 8) ? (uint8) (1u << partner_slot) : 0;

	if (attno <= 0 || bit == 0)
		return;
	for (i = 0; i < rp->num_eq_join; i++)
	{
		if (rp->eq_join_atts[i] == attno)
		{
			rp->eq_join_partners[i] |= bit;
			return;
		}
	}
	if (rp->num_eq_join < YAAP_OLTP_MAX_TRACKED_ATTS)
	{
		rp->eq_join_atts[rp->num_eq_join] = attno;
		rp->eq_join_partners[rp->num_eq_join] = bit;
		rp->num_eq_join++;
	}
}

static uint8
pg_yaap_join_att_partners(const YaapOltpRelPreds *rp, AttrNumber attno)
{
	int			i;

	for (i = 0; i < rp->num_eq_join; i++)
	{
		if (rp->eq_join_atts[i] == attno)
			return rp->eq_join_partners[i];
	}
	return 0;
}

static bool
pg_yaap_has_att(const AttrNumber *atts, int count, AttrNumber attno)
{
	int			i;

	for (i = 0; i < count; i++)
	{
		if (atts[i] == attno)
			return true;
	}
	return false;
}

static const Node *
pg_yaap_unwrap_relabel(const Node *expr)
{
	while (expr != NULL && IsA(expr, RelabelType))
		expr = (const Node *) ((const RelabelType *) expr)->arg;
	return expr;
}

static bool
pg_yaap_is_const_or_extern_param(const Node *expr)
{
	const Node *unwrapped = pg_yaap_unwrap_relabel(expr);

	if (unwrapped == NULL)
		return false;
	if (IsA(unwrapped, Const))
		return !((const Const *) unwrapped)->constisnull;
	if (IsA(unwrapped, Param))
		return ((const Param *) unwrapped)->paramkind == PARAM_EXTERN;
	return false;
}

static const Var *
pg_yaap_extract_base_var(const Node *expr)
{
	const Node *unwrapped = pg_yaap_unwrap_relabel(expr);

	if (unwrapped != NULL && IsA(unwrapped, Var))
	{
		const Var  *v = (const Var *) unwrapped;

		if (v->varlevelsup == 0 && v->varattno > 0)
			return v;
	}
	return NULL;
}

static int
pg_yaap_find_rel_slot(const YaapOltpRelPreds *rels, int nrels, Index rtindex)
{
	int			i;

	for (i = 0; i < nrels; i++)
	{
		if (rels[i].rtindex == rtindex)
			return i;
	}
	return -1;
}

static void
pg_yaap_collect_oltp_quals(const Node *qual, YaapOltpRelPreds *rels, int nrels)
{
	if (qual == NULL)
		return;

	if (IsA(qual, List))
	{
		ListCell   *lc;

		foreach(lc, (const List *) qual)
			pg_yaap_collect_oltp_quals((const Node *) lfirst(lc), rels, nrels);
		return;
	}

	if (IsA(qual, BoolExpr))
	{
		const BoolExpr *be = (const BoolExpr *) qual;

		if (be->boolop == AND_EXPR)
		{
			ListCell   *lc;

			foreach(lc, be->args)
				pg_yaap_collect_oltp_quals((const Node *) lfirst(lc), rels, nrels);
		}
		return;
	}

	if (IsA(qual, OpExpr))
	{
		const OpExpr *op = (const OpExpr *) qual;
		const Node *lhs;
		const Node *rhs;
		const Var  *lvar;
		const Var  *rvar;
		char	   *opname;

		if (list_length(op->args) != 2)
			return;
		lhs = (const Node *) linitial(op->args);
		rhs = (const Node *) lsecond(op->args);
		opname = get_opname(op->opno);
		if (opname == NULL)
			return;

		lvar = pg_yaap_extract_base_var(lhs);
		rvar = pg_yaap_extract_base_var(rhs);

		if (strcmp(opname, "=") == 0)
		{
			if (lvar != NULL && pg_yaap_is_const_or_extern_param(rhs))
			{
				int			slot = pg_yaap_find_rel_slot(rels, nrels, lvar->varno);

				if (slot >= 0)
					pg_yaap_record_att(rels[slot].eq_const_atts,
									   &rels[slot].num_eq_const,
									   lvar->varattno);
			}
			else if (rvar != NULL && pg_yaap_is_const_or_extern_param(lhs))
			{
				int			slot = pg_yaap_find_rel_slot(rels, nrels, rvar->varno);

				if (slot >= 0)
					pg_yaap_record_att(rels[slot].eq_const_atts,
									   &rels[slot].num_eq_const,
									   rvar->varattno);
			}
			else if (lvar != NULL && rvar != NULL && lvar->varno != rvar->varno)
			{
				int			lslot = pg_yaap_find_rel_slot(rels, nrels, lvar->varno);
				int			rslot = pg_yaap_find_rel_slot(rels, nrels, rvar->varno);

				if (lslot >= 0 && rslot >= 0)
				{
					pg_yaap_record_join_att(&rels[lslot], lvar->varattno, rslot);
					pg_yaap_record_join_att(&rels[rslot], rvar->varattno, lslot);
				}
			}
		}
		else if (strcmp(opname, "<") == 0 || strcmp(opname, "<=") == 0)
		{
			if (lvar != NULL && pg_yaap_is_const_or_extern_param(rhs))
			{
				int			slot = pg_yaap_find_rel_slot(rels, nrels, lvar->varno);

				if (slot >= 0)
					pg_yaap_record_att(rels[slot].upper_const_atts,
									   &rels[slot].num_upper_const,
									   lvar->varattno);
			}
			else if (rvar != NULL && pg_yaap_is_const_or_extern_param(lhs))
			{
				int			slot = pg_yaap_find_rel_slot(rels, nrels, rvar->varno);

				if (slot >= 0)
					pg_yaap_record_att(rels[slot].lower_const_atts,
									   &rels[slot].num_lower_const,
									   rvar->varattno);
			}
		}
		else if (strcmp(opname, ">") == 0 || strcmp(opname, ">=") == 0)
		{
			if (lvar != NULL && pg_yaap_is_const_or_extern_param(rhs))
			{
				int			slot = pg_yaap_find_rel_slot(rels, nrels, lvar->varno);

				if (slot >= 0)
					pg_yaap_record_att(rels[slot].lower_const_atts,
									   &rels[slot].num_lower_const,
									   lvar->varattno);
			}
			else if (rvar != NULL && pg_yaap_is_const_or_extern_param(lhs))
			{
				int			slot = pg_yaap_find_rel_slot(rels, nrels, rvar->varno);

				if (slot >= 0)
					pg_yaap_record_att(rels[slot].upper_const_atts,
									   &rels[slot].num_upper_const,
									   rvar->varattno);
			}
		}

		pfree(opname);
	}
}

static bool
pg_yaap_collect_flat_inner_rels(const Query *parse,
								const Node *from_node,
								YaapOltpRelPreds *rels,
								int *nrels,
								const Node **join_quals,
								int *num_join_quals)
{
	if (from_node == NULL)
		return false;

	if (IsA(from_node, RangeTblRef))
	{
		Index		rtindex = ((const RangeTblRef *) from_node)->rtindex;
		const RangeTblEntry *rte;

		if (*nrels >= YAAP_OLTP_MAX_JOIN_RELS || rtindex == 0 || rtindex > (Index) list_length(parse->rtable))
			return false;
		rte = rt_fetch(rtindex, parse->rtable);
		if (rte->rtekind != RTE_RELATION ||
			rte->relid < FirstNormalObjectId ||
			rte->tablesample != NULL)
			return false;

		memset(&rels[*nrels], 0, sizeof(YaapOltpRelPreds));
		rels[*nrels].rtindex = rtindex;
		rels[*nrels].relid = rte->relid;
		(*nrels)++;
		return true;
	}

	if (IsA(from_node, JoinExpr))
	{
		const JoinExpr *j = (const JoinExpr *) from_node;

		if (j->jointype != JOIN_INNER || j->isNatural)
			return false;
		if (!pg_yaap_collect_flat_inner_rels(parse, j->larg, rels, nrels, join_quals, num_join_quals))
			return false;
		if (!pg_yaap_collect_flat_inner_rels(parse, j->rarg, rels, nrels, join_quals, num_join_quals))
			return false;
		if (j->quals != NULL)
		{
			if (*num_join_quals >= YAAP_OLTP_MAX_JOIN_RELS)
				return false;
			join_quals[(*num_join_quals)++] = j->quals;
		}
		return true;
	}

	return false;
}

typedef struct YaapOltpRelIndexSummary
{
	bool		is_large;
	bool		selective_driving;
	int			num_unique_reqs;
	uint8		unique_req_masks[YAAP_OLTP_MAX_TRACKED_ATTS];
} YaapOltpRelIndexSummary;

/*
 * Check whether an index's nkeys columns can all be satisfied by eq_const_atts
 * plus equality joins to a single bitmask of required partner tables. If an
 * attribute is equated to multiple tables (a.k = b.k AND a.k = c.k), any one
 * of those partners suffices; record up to YAAP_OLTP_MAX_TRACKED_ATTS disjunct
 * requirement masks for this relation.
 */
static void
pg_yaap_record_unique_req_masks(YaapOltpRelIndexSummary *sum,
								const uint8 *key_partner_masks,
								int num_join_keys,
								int idx,
								uint8 acc_mask)
{
	int			p;

	if (sum->num_unique_reqs >= YAAP_OLTP_MAX_TRACKED_ATTS)
		return;
	if (idx == num_join_keys)
	{
		if (acc_mask != 0)
		{
			int			m;

			for (m = 0; m < sum->num_unique_reqs; m++)
			{
				if (sum->unique_req_masks[m] == acc_mask)
					return;
			}
			sum->unique_req_masks[sum->num_unique_reqs++] = acc_mask;
		}
		return;
	}
	for (p = 0; p < YAAP_OLTP_MAX_JOIN_RELS; p++)
	{
		if ((key_partner_masks[idx] & (1u << p)) != 0)
			pg_yaap_record_unique_req_masks(sum,
											key_partner_masks,
											num_join_keys,
											idx + 1,
											(uint8) (acc_mask | (uint8) (1u << p)));
	}
}

static void
pg_yaap_inspect_rel_indexes(const YaapOltpRelPreds *rp,
							YaapOltpRelIndexSummary *out_sum)
{
	Relation	rel;
	List	   *index_oids;
	ListCell   *lc;

	memset(out_sum, 0, sizeof(*out_sum));

	/*
	 * The planner already holds AccessShareLock on every RTE_RELATION in the
	 * query, so NoLock avoids redundant lock-table traffic. Inspect unique
	 * B-tree join-lookup indexes even on small dimension/lookup tables (< 1000
	 * pages) so a selective indexed lookup on a large table joined against a
	 * small PK lookup table is also recognized as an OLTP point join.
	 */
	rel = table_open(rp->relid, NoLock);
	out_sum->is_large = (rel->rd_rel->relpages >= YAAP_AUTO_ROUTING_MIN_INDEXED_OLTP_PAGES);

	index_oids = RelationGetIndexList(rel);
	foreach(lc, index_oids)
	{
		Oid			idx_oid = lfirst_oid(lc);
		Relation	idx_rel = relation_open(idx_oid, AccessShareLock);
		Form_pg_index idx_form = idx_rel->rd_index;
		int			nkeys;
		int			k;
		int			eq_const_prefix = 0;
		bool		has_bounded_next = false;
		bool		all_covered_by_join_or_const = true;
		uint8		join_key_partners[INDEX_MAX_KEYS];
		int			num_join_keys = 0;

		if (idx_form == NULL ||
			idx_rel->rd_rel->relam != BTREE_AM_OID ||
			!idx_form->indisvalid ||
			!idx_form->indisready ||
			!idx_form->indislive ||
			RelationGetIndexPredicate(idx_rel) != NIL)
		{
			relation_close(idx_rel, AccessShareLock);
			continue;
		}

		nkeys = idx_form->indnkeyatts;
		if (nkeys <= 0 || nkeys > INDEX_MAX_KEYS)
		{
			relation_close(idx_rel, AccessShareLock);
			continue;
		}

		for (k = 0; k < nkeys; k++)
		{
			AttrNumber	attno = idx_form->indkey.values[k];
			bool		is_const_eq;
			uint8		partners;

			if (attno <= 0)
			{
				all_covered_by_join_or_const = false;
				break;
			}
			is_const_eq = pg_yaap_has_att(rp->eq_const_atts, rp->num_eq_const, attno);
			if (k == eq_const_prefix && is_const_eq)
			{
				eq_const_prefix++;
			}
			else if (k == eq_const_prefix && !has_bounded_next &&
					 pg_yaap_has_att(rp->lower_const_atts, rp->num_lower_const, attno) &&
					 pg_yaap_has_att(rp->upper_const_atts, rp->num_upper_const, attno))
			{
				has_bounded_next = true;
			}

			if (!is_const_eq)
			{
				partners = pg_yaap_join_att_partners(rp, attno);
				if (partners != 0)
					join_key_partners[num_join_keys++] = partners;
				else
					all_covered_by_join_or_const = false;
			}
		}

		if ((idx_form->indisunique && eq_const_prefix == nkeys) ||
			eq_const_prefix >= 3 ||
			(eq_const_prefix >= 2 && (has_bounded_next || eq_const_prefix == nkeys)))
		{
			out_sum->selective_driving = true;
		}

		if (idx_form->indisunique && all_covered_by_join_or_const && num_join_keys > 0)
			pg_yaap_record_unique_req_masks(out_sum, join_key_partners, num_join_keys, 0, 0);

		relation_close(idx_rel, AccessShareLock);
	}

	list_free(index_oids);
	table_close(rel, NoLock);
}

/*
 * Detect selective indexed OLTP queries on large tables (e.g. TPC-C Delivery,
 * Payment/OrderStatus customer-by-name, StockLevel) that have a flat 1..4-table
 * shape with an aggregate, ORDER BY, or inner join, where PostgreSQL's B-tree
 * index scan + nested-loop unique lookups touch only tens of rows while YAAP's
 * full-table SeqScan would scan millions of rows.
 */
static bool
pg_yaap_is_selective_indexed_oltp_query(const Query *parse)
{
	YaapOltpRelPreds rels[YAAP_OLTP_MAX_JOIN_RELS];
	YaapOltpRelIndexSummary sums[YAAP_OLTP_MAX_JOIN_RELS];
	int			nrels = 0;
	const Node *join_quals[YAAP_OLTP_MAX_JOIN_RELS];
	int			num_join_quals = 0;
	ListCell   *lc;
	int			i;
	bool		any_large = false;
	uint8		all_mask;

	if (parse == NULL ||
		parse->commandType != CMD_SELECT ||
		parse->jointree == NULL ||
		parse->jointree->fromlist == NIL ||
		parse->groupClause != NIL ||
		parse->groupingSets != NIL ||
		parse->havingQual != NULL ||
		parse->hasGroupRTE ||
		parse->hasWindowFuncs ||
		parse->windowClause != NIL ||
		parse->distinctClause != NIL ||
		parse->setOperations != NULL ||
		parse->hasSubLinks ||
		parse->cteList != NIL)
		return false;

	foreach(lc, parse->jointree->fromlist)
	{
		if (!pg_yaap_collect_flat_inner_rels(parse,
											 (const Node *) lfirst(lc),
											 rels,
											 &nrels,
											 join_quals,
											 &num_join_quals))
			return false;
	}

	if (nrels < 1 || nrels > YAAP_OLTP_MAX_JOIN_RELS)
		return false;

	pg_yaap_collect_oltp_quals(parse->jointree->quals, rels, nrels);
	for (i = 0; i < num_join_quals; i++)
		pg_yaap_collect_oltp_quals(join_quals[i], rels, nrels);

	if (nrels == 1)
	{
		if (rels[0].num_eq_const == 0)
			return false;
		pg_yaap_inspect_rel_indexes(&rels[0], &sums[0]);
		return sums[0].is_large && sums[0].selective_driving;
	}

	/*
	 * 2..4-table inner join: require at least one large table, and at least
	 * one selective driving relation from which all remaining relations are
	 * topologically reachable via step-by-step unique B-tree index lookups.
	 */
	for (i = 0; i < nrels; i++)
	{
		if (rels[i].num_eq_join == 0)
			return false;
		pg_yaap_inspect_rel_indexes(&rels[i], &sums[i]);
		if (sums[i].is_large)
			any_large = true;
	}
	if (!any_large)
		return false;

	all_mask = (uint8) ((1u << nrels) - 1u);
	for (i = 0; i < nrels; i++)
	{
		uint8		resolved;
		bool		progressed = true;

		if (!sums[i].selective_driving)
			continue;
		resolved = (uint8) (1u << i);
		while (progressed && resolved != all_mask)
		{
			int			j;

			progressed = false;
			for (j = 0; j < nrels; j++)
			{
				int			m;

				if ((resolved & (1u << j)) != 0)
					continue;
				if (sums[j].selective_driving)
				{
					/* Another table independently selective on constants alone
					 * (still required to have num_eq_join > 0 above). */
					for (m = 0; m < rels[j].num_eq_join; m++)
					{
						if ((rels[j].eq_join_partners[m] & resolved) != 0)
						{
							resolved |= (uint8) (1u << j);
							progressed = true;
							break;
						}
					}
					if ((resolved & (1u << j)) != 0)
						continue;
				}
				for (m = 0; m < sums[j].num_unique_reqs; m++)
				{
					uint8		req = sums[j].unique_req_masks[m];

					if (req != 0 && (req & resolved) == req)
					{
						resolved |= (uint8) (1u << j);
						progressed = true;
						break;
					}
				}
			}
		}
		if (resolved == all_mask)
			return true;
	}
	return false;
}

static bool
pg_yaap_user_rels_below_min_pages(const YaapQueryTreeProfile *profile)
{
	int64		total_pages = 0;
	int			i;

	if (pg_yaap_auto_routing_min_pages <= 0 ||
		profile == NULL ||
		profile->num_unique_user_relids <= 0 ||
		profile->user_relids_overflow ||
		profile->other_from_refs > 0)
		return false;

	for (i = 0; i < profile->num_unique_user_relids; i++)
	{
		Relation	rel = table_open(profile->user_relids[i], AccessShareLock);
		char		relkind = rel->rd_rel->relkind;
		bool		has_subclass = rel->rd_rel->relhassubclass;
		int64		pages = (int64) Max(rel->rd_rel->relpages, 0);

		if ((relkind != RELKIND_RELATION && relkind != RELKIND_MATVIEW) ||
			has_subclass)
		{
			table_close(rel, AccessShareLock);
			return false;
		}
		if (RELKIND_HAS_STORAGE(relkind))
		{
			BlockNumber phys_blocks = RelationGetNumberOfBlocks(rel);

			if ((int64) phys_blocks > pages)
				pages = (int64) phys_blocks;
		}
		table_close(rel, AccessShareLock);

		total_pages += pages;
		if (total_pages >= (int64) pg_yaap_auto_routing_min_pages)
			return false;
	}
	return total_pages < (int64) pg_yaap_auto_routing_min_pages;
}

static bool
pg_yaap_should_route_query_to_yaap(const Query *parse, ParamListInfo boundParams)
{
	YaapQueryTreeProfile profile;
	int			total_sources;

	if (parse == NULL || parse->commandType != CMD_SELECT)
		return false;
	if (pg_yaap_routing_mode == YAAP_ROUTING_FORCE)
		return true;

	memset(&profile, 0, sizeof(profile));
	profile.bound_params = boundParams;
	(void) pg_yaap_profile_query_tree_walker((Node *) unconstify(Query *, parse), &profile);
	if (profile.extra_visited_ctes != NIL)
		list_free(profile.extra_visited_ctes);

	if (profile.has_pg_only_feature)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: routing_mode=auto bypassed query with PostgreSQL-only feature");
		return false;
	}

	/* Table-free queries and pure system-catalog queries stay on PostgreSQL. */
	if (profile.user_rel_refs == 0)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: routing_mode=auto bypassed query with zero user tables (catalog_rels=%d, other_sources=%d)",
				 profile.catalog_rel_refs,
				 profile.other_from_refs);
		return false;
	}

	total_sources = profile.user_rel_refs + profile.catalog_rel_refs + profile.other_from_refs;
	if (total_sources > 1)
		profile.has_olap_feature = true;

	if (!profile.has_olap_feature)
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: routing_mode=auto bypassed single-table non-OLAP query to PostgreSQL");
		return false;
	}

	if (pg_yaap_is_selective_indexed_oltp_query(parse))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: routing_mode=auto bypassed selective indexed OLTP query to PostgreSQL");
		return false;
	}

	if (pg_yaap_user_rels_below_min_pages(&profile))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: routing_mode=auto bypassed small-table query below auto_routing_min_pages (%d)",
				 pg_yaap_auto_routing_min_pages);
		return false;
	}

	return true;
}

void
_PG_init(void)
{
	pg_yaap_init_host_adapter();
	pg_yaap_resolve_bgworker_library_path();
	if (GetExtensibleNodeMethods("YaapPlanTag", true) == NULL)
		RegisterExtensibleNodeMethods(&yaap_plan_tag_methods);
	if (GetCustomScanMethods("YaapPlan", true) == NULL)
		RegisterCustomScanMethods(&yaap_plan_scan_methods);

	pg_yaap_register_gucs();
	pg_yaap_init_state_table();
	RegisterXactCallback(pg_yaap_xact_callback, NULL);
	before_shmem_exit(pg_yaap_proc_exit_release_jit_contexts, (Datum) 0);

	prev_planner_hook = planner_hook;
	planner_hook = pg_yaap_planner_hook;

	prev_ProcessUtility = ProcessUtility_hook;
	ProcessUtility_hook = pg_yaap_ProcessUtility;

	prev_ExplainOneQuery = ExplainOneQuery_hook;
	ExplainOneQuery_hook = pg_yaap_ExplainOneQuery;

	prev_ExecutorStart = ExecutorStart_hook;
	ExecutorStart_hook = pg_yaap_ExecutorStart;

	prev_ExecutorRun = ExecutorRun_hook;
	ExecutorRun_hook = pg_yaap_ExecutorRun;

	prev_ExecutorFinish = ExecutorFinish_hook;
	ExecutorFinish_hook = pg_yaap_ExecutorFinish;

	prev_ExecutorEnd = ExecutorEnd_hook;
	ExecutorEnd_hook = pg_yaap_ExecutorEnd;
}

void
_PG_fini(void)
{
	UnregisterXactCallback(pg_yaap_xact_callback, NULL);
	planner_hook = prev_planner_hook;
	ProcessUtility_hook = prev_ProcessUtility;
	ExplainOneQuery_hook = prev_ExplainOneQuery;
	ExecutorStart_hook = prev_ExecutorStart;
	ExecutorRun_hook = prev_ExecutorRun;
	ExecutorFinish_hook = prev_ExecutorFinish;
	ExecutorEnd_hook = prev_ExecutorEnd;
}

static PlannedStmt *
pg_yaap_planner_hook(PG_YAAP_PLANNER_HOOK_PARAMS)
{
	PlannedStmt *result = NULL;
	void *optimizer_bundle = NULL;
	PG_YAAP_PLANNER_HOOK_UNUSED();

	if (IsParallelWorker() || IsInParallelMode() || pg_yaap_executor_nesting > 0)
	{
		if (prev_planner_hook)
			return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
		return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	}

	if (pg_yaap_utility_nesting > 0 &&
		pg_yaap_utility_nesting != pg_yaap_explain_nesting)
	{
		if (prev_planner_hook)
			return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
		return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	}

	if (parse == NULL || parse->commandType != CMD_SELECT ||
		parse->utilityStmt != NULL || parse->targetList == NIL ||
		parse->hasModifyingCTE ||
		pg_yaap_has_unsupported_cursor_options(cursorOptions))
	{
		if (prev_planner_hook)
			return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
		return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	}

	/*
	 * PL/pgSQL's exec_save_simple_expr() (called via SPI_plan_get_cached_plan
	 * with an active error_context_stack) requires a Result plan node for any
	 * single-expression table-free query matching exec_is_simple_query().
	 * Returning a CustomScan raises "unexpected plan node type: 355".
	 */
	if (error_context_stack != NULL && pg_yaap_is_simple_table_free_query(parse))
	{
		if (prev_planner_hook)
			return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
		return PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	}

	if (pg_yaap_enabled && pg_yaap_should_route_query_to_yaap(parse, boundParams))
		(void) pg_yaap_try_build_optimizer_plan(parse, boundParams, &optimizer_bundle);

	if (pg_yaap_enabled && optimizer_bundle != NULL)
	{
		uint64 plan_id = pg_yaap_register_optimizer_plan_id(
			optimizer_bundle, CurrentMemoryContext);
		void *registered_bundle = pg_yaap_lookup_optimizer_plan_by_id(plan_id);
		result = pg_yaap_build_plannedstmt(parse, plan_id);
		pg_yaap_populate_plannedstmt_deps(result, parse, registered_bundle);
		return result;
	}

	if (prev_planner_hook)
		return PG_YAAP_CALL_PLANNER(prev_planner_hook, parse, query_string, cursorOptions, boundParams);
	result = PG_YAAP_CALL_PLANNER(standard_planner, parse, query_string, cursorOptions, boundParams);
	return result;
}

static void
pg_yaap_ProcessUtility(PlannedStmt *pstmt,
						 const char *queryString,
						 bool readOnlyTree,
						 ProcessUtilityContext context,
						 ParamListInfo params,
						 QueryEnvironment *queryEnv,
						 DestReceiver *dest,
						 QueryCompletion *qc)
{
	Node *utility_stmt = pstmt != NULL ? pstmt->utilityStmt : NULL;
	bool is_explain_execute = false;
	volatile bool skip_nesting;

	if (utility_stmt != NULL && IsA(utility_stmt, ExplainStmt))
	{
		Node *equery = ((ExplainStmt *) utility_stmt)->query;

		if (equery != NULL && IsA(equery, ExecuteStmt))
			is_explain_execute = true;
		else if (equery != NULL && IsA(equery, Query) &&
				 ((Query *) equery)->commandType == CMD_UTILITY &&
				 ((Query *) equery)->utilityStmt != NULL &&
				 IsA(((Query *) equery)->utilityStmt, ExecuteStmt))
			is_explain_execute = true;
	}

	skip_nesting = utility_stmt != NULL &&
		(IsA(utility_stmt, ExecuteStmt) || is_explain_execute);

	if (!skip_nesting)
		pg_yaap_utility_nesting++;
	PG_TRY();
	{
		if (prev_ProcessUtility)
			prev_ProcessUtility(pstmt, queryString, readOnlyTree, context, params, queryEnv, dest, qc);
		else
			standard_ProcessUtility(pstmt, queryString, readOnlyTree, context, params, queryEnv, dest, qc);
		if (!skip_nesting)
			pg_yaap_utility_nesting--;
	}
	PG_CATCH();
	{
		if (!skip_nesting)
			pg_yaap_utility_nesting--;
		PG_RE_THROW();
	}
	PG_END_TRY();
}

static void
pg_yaap_ExplainOneQuery(Query *query,
						  int cursorOptions,
						  IntoClause *into,
						  ExplainState *es,
						  const char *queryString,
						  ParamListInfo params,
						  QueryEnvironment *queryEnv)
{
	void *optimizer_bundle = NULL;

	if (IsParallelWorker() || IsInParallelMode() || pg_yaap_executor_nesting > 0)
	{
		if (prev_ExplainOneQuery)
			prev_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
		else
			standard_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
		return;
	}

	if (pg_yaap_enabled && query != NULL && query->commandType == CMD_SELECT &&
		query->targetList != NIL && !query->hasModifyingCTE &&
		into == NULL && !pg_yaap_has_unsupported_cursor_options(cursorOptions) &&
		!(es != NULL && es->analyze) &&
		pg_yaap_should_route_query_to_yaap(query, params))
		(void) pg_yaap_try_build_optimizer_plan(query, params, &optimizer_bundle);

	if (pg_yaap_enabled && optimizer_bundle != NULL)
	{
		ExplainOpenGroup("Query", NULL, true, es);
		pg_yaap_explain_optimizer_properties(optimizer_bundle, es);
		ExplainCloseGroup("Query", NULL, true, es);
		pg_yaap_discard_optimizer_plan(optimizer_bundle);
		return;
	}

	if (es != NULL && es->analyze && into == NULL &&
		!pg_yaap_has_unsupported_cursor_options(cursorOptions))
	{
		int saved_nesting = pg_yaap_explain_nesting;
		pg_yaap_explain_nesting = pg_yaap_utility_nesting;
		PG_TRY();
		{
			if (prev_ExplainOneQuery)
				prev_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
			else
				standard_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
		}
		PG_CATCH();
		{
			pg_yaap_explain_nesting = saved_nesting;
			PG_RE_THROW();
		}
		PG_END_TRY();
		pg_yaap_explain_nesting = saved_nesting;
		return;
	}
	if (prev_ExplainOneQuery)
		prev_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
	else
		standard_ExplainOneQuery(query, cursorOptions, into, es, queryString, params, queryEnv);
}

/*
 * pg_yaap_flatten_subquery_permissions
 *
 * PostgreSQL's planner copies the rangetable entries and RTEPermissionInfos of
 * every query level (derived tables, CTE bodies, set-operation arms, expanded
 * views, SubLink subqueries) into PlannedStmt->rtable / ->permInfos, and the
 * executor checks that flat list once (setrefs.c, add_rte_to_flat_rtable).
 * The optimizer-only PlannedStmt built here only carried the top-level query's
 * entries, so relations referenced from a lower query level were executed
 * without any privilege check: `SELECT * FROM (SELECT * FROM t) s`, a CTE, a
 * UNION arm or a security_invoker view let a user read tables it holds no
 * SELECT privilege on.
 *
 * Append copies of the lower-level entries.  Top-level RTE indexes are kept, so
 * every varno that references the top-level rtable stays valid.
 */
typedef struct YaapPermissionFlattenContext
{
	List	  **rtable;			/* PlannedStmt->rtable being extended */
	List	  **permInfos;		/* PlannedStmt->permInfos being extended */
	List	   *current_rteperminfos;	/* rteperminfos of the query level being walked */
	Query	   *current_query;
	Bitmapset  *current_from_rtes;
	int			query_level;	/* 1 = top-level query */
	bool		unplanned_subquery;
	bool		enclosing_singleton_const_false;
	bool		inherit_singleton_const_false;
	bool		eval_const_error;
	bool		capture_rethrow;
	ErrorData  *rethrow_edata;
} YaapPermissionFlattenContext;

static Node *
pg_yaap_prune_const_false_quals(Node *qual)
{
	if (qual == NULL)
		return NULL;
	if (IsA(qual, Const))
	{
		const Const *c = (const Const *) qual;

		if (c->constisnull || (c->consttype == BOOLOID && !DatumGetBool(c->constvalue)))
			return (Node *) makeBoolConst(false, false);
		return qual;
	}
	if (IsA(qual, List))
	{
		List	   *qlist = (List *) qual;
		List	   *new_list = NIL;
		bool		saw_const_false = false;
		ListCell   *lc;

		foreach(lc, qlist)
		{
			Node	   *sub = pg_yaap_prune_const_false_quals((Node *) lfirst(lc));

			if (sub != NULL && IsA(sub, Const))
			{
				const Const *sc = (const Const *) sub;

				if (sc->constisnull || (sc->consttype == BOOLOID && !DatumGetBool(sc->constvalue)))
					saw_const_false = true;
			}
			new_list = lappend(new_list, sub);
		}
		if (saw_const_false && !contain_volatile_functions((Node *) new_list))
			return (Node *) list_make1(makeBoolConst(false, false));
		return (Node *) new_list;
	}
	if (IsA(qual, BoolExpr))
	{
		BoolExpr   *be = (BoolExpr *) qual;

		if (be->boolop == AND_EXPR)
		{
			List	   *new_args = NIL;
			bool		saw_const_false = false;
			ListCell   *lc;

			foreach(lc, be->args)
			{
				Node	   *sub = pg_yaap_prune_const_false_quals((Node *) lfirst(lc));

				if (sub != NULL && IsA(sub, Const))
				{
					const Const *sc = (const Const *) sub;

					if (sc->constisnull || (sc->consttype == BOOLOID && !DatumGetBool(sc->constvalue)))
						saw_const_false = true;
				}
				new_args = lappend(new_args, sub);
			}
			be->args = new_args;
			if (saw_const_false && !contain_volatile_functions((Node *) be))
				return (Node *) makeBoolConst(false, false);
		}
	}
	return qual;
}

static void
pg_yaap_collect_nonnullable_rtindexes(Node *jtnode, Bitmapset **out)
{
	if (jtnode == NULL)
		return;
	if (IsA(jtnode, RangeTblRef))
	{
		*out = bms_add_member(*out, ((RangeTblRef *) jtnode)->rtindex);
		return;
	}
	if (IsA(jtnode, FromExpr))
	{
		FromExpr   *fe = (FromExpr *) jtnode;
		ListCell   *lc;

		foreach(lc, fe->fromlist)
			pg_yaap_collect_nonnullable_rtindexes((Node *) lfirst(lc), out);
		return;
	}
	if (IsA(jtnode, JoinExpr))
	{
		JoinExpr   *je = (JoinExpr *) jtnode;

		switch (je->jointype)
		{
			case JOIN_INNER:
				pg_yaap_collect_nonnullable_rtindexes(je->larg, out);
				pg_yaap_collect_nonnullable_rtindexes(je->rarg, out);
				break;
			case JOIN_LEFT:
			case JOIN_SEMI:
			case JOIN_ANTI:
				pg_yaap_collect_nonnullable_rtindexes(je->larg, out);
				break;
			case JOIN_RIGHT:
				pg_yaap_collect_nonnullable_rtindexes(je->rarg, out);
				break;
			default:
				break;
		}
	}
}

static void
pg_yaap_collect_all_jointree_rtindexes(const Node *jtnode, Bitmapset **out)
{
	if (jtnode == NULL)
		return;
	if (IsA(jtnode, RangeTblRef))
	{
		*out = bms_add_member(*out, ((const RangeTblRef *) jtnode)->rtindex);
		return;
	}
	if (IsA(jtnode, FromExpr))
	{
		const FromExpr *fe = (const FromExpr *) jtnode;
		ListCell   *lc;

		foreach(lc, fe->fromlist)
			pg_yaap_collect_all_jointree_rtindexes((const Node *) lfirst(lc), out);
		return;
	}
	if (IsA(jtnode, JoinExpr))
	{
		const JoinExpr *je = (const JoinExpr *) jtnode;

		pg_yaap_collect_all_jointree_rtindexes(je->larg, out);
		pg_yaap_collect_all_jointree_rtindexes(je->rarg, out);
	}
}

static bool
pg_yaap_rte_is_in_from(const Query *q,
					   const Bitmapset *from_rtes,
					   const RangeTblEntry *target_rte)
{
	ListCell   *lc;
	int			rti = 1;

	if (q == NULL || target_rte == NULL || bms_is_empty(from_rtes))
		return false;
	foreach(lc, q->rtable)
	{
		if ((const RangeTblEntry *) lfirst(lc) == target_rte)
			return bms_is_member(rti, from_rtes);
		rti++;
	}
	return false;
}

static bool
pg_yaap_is_simple_pullup_subquery(const Query *subq)
{
	if (subq == NULL ||
		subq->commandType != CMD_SELECT ||
		subq->setOperations != NULL ||
		subq->hasAggs ||
		subq->hasWindowFuncs ||
		subq->hasTargetSRFs ||
		subq->hasModifyingCTE ||
		subq->hasForUpdate ||
		subq->rowMarks != NIL ||
		subq->groupClause != NIL ||
		subq->groupingSets != NIL ||
		subq->havingQual != NULL ||
		subq->windowClause != NIL ||
		subq->distinctClause != NIL ||
		subq->limitOffset != NULL ||
		subq->limitCount != NULL ||
		subq->cteList != NIL ||
		subq->hasGroupRTE)
		return false;
	if ((subq->jointree == NULL || subq->jointree->fromlist == NIL) &&
		contain_volatile_functions((Node *) subq->targetList))
		return false;
	return true;
}

static const CommonTableExpr *
pg_yaap_lookup_inlined_level0_cte(const Query *q, const RangeTblEntry *rte)
{
	ListCell   *lc;

	if (q == NULL || rte == NULL ||
		rte->rtekind != RTE_CTE ||
		rte->ctelevelsup != 0 ||
		rte->self_reference ||
		rte->ctename == NULL)
		return NULL;
	foreach(lc, q->cteList)
	{
		const CommonTableExpr *cte = lfirst_node(CommonTableExpr, lc);

		if (cte != NULL &&
			!cte->cterecursive &&
			cte->ctematerialized != CTEMaterializeAlways &&
			cte->cterefcount == 1 &&
			cte->ctename != NULL &&
			strcmp(cte->ctename, rte->ctename) == 0 &&
			cte->ctequery != NULL &&
			IsA(cte->ctequery, Query))
			return cte;
	}
	return NULL;
}

static bool
pg_yaap_query_has_rte_subquery(const Query *q)
{
	ListCell   *lc;

	if (q == NULL)
		return false;
	foreach(lc, q->rtable)
	{
		const RangeTblEntry *rte = lfirst_node(RangeTblEntry, lc);

		if (rte != NULL && rte->rtekind == RTE_SUBQUERY && rte->subquery != NULL)
			return true;
	}
	return false;
}

static bool
pg_yaap_quals_have_const_false_or_null(const Node *qual)
{
	if (qual == NULL)
		return false;
	if (IsA(qual, Const))
	{
		const Const *c = (const Const *) qual;

		return c->constisnull ||
			   (c->consttype == BOOLOID && !DatumGetBool(c->constvalue));
	}
	if (IsA(qual, List))
	{
		ListCell   *lc;

		foreach(lc, (const List *) qual)
		{
			if (pg_yaap_quals_have_const_false_or_null((const Node *) lfirst(lc)))
				return true;
		}
		return false;
	}
	if (IsA(qual, BoolExpr))
	{
		const BoolExpr *be = (const BoolExpr *) qual;

		if (be->boolop == AND_EXPR)
		{
			ListCell   *lc;

			foreach(lc, be->args)
			{
				if (pg_yaap_quals_have_const_false_or_null((const Node *) lfirst(lc)))
					return true;
			}
		}
	}
	return false;
}

static int
pg_yaap_count_effective_from_rels(const Query *q, const Node *jtnode, int depth)
{
	if (q == NULL || jtnode == NULL || depth > 16)
		return 0;
	if (IsA(jtnode, RangeTblRef))
	{
		Index		rti = ((const RangeTblRef *) jtnode)->rtindex;

		if (rti > 0 && rti <= (Index) list_length(q->rtable))
		{
			const RangeTblEntry *rte = rt_fetch(rti, q->rtable);

			if (rte != NULL && rte->rtekind == RTE_SUBQUERY &&
				!rte->security_barrier &&
				pg_yaap_is_simple_pullup_subquery(rte->subquery))
			{
				if (rte->subquery->jointree == NULL ||
					rte->subquery->jointree->fromlist == NIL)
					return 1;
				return pg_yaap_count_effective_from_rels(
					rte->subquery, (const Node *) rte->subquery->jointree, depth + 1);
			}
			if (rte != NULL && rte->rtekind == RTE_CTE)
			{
				const CommonTableExpr *cte = pg_yaap_lookup_inlined_level0_cte(q, rte);

				if (cte != NULL &&
					pg_yaap_is_simple_pullup_subquery((const Query *) cte->ctequery))
				{
					const Query *cq = (const Query *) cte->ctequery;

					if (cq->jointree == NULL || cq->jointree->fromlist == NIL)
						return 1;
					return pg_yaap_count_effective_from_rels(
						cq, (const Node *) cq->jointree, depth + 1);
				}
			}
		}
		return 1;
	}
	if (IsA(jtnode, FromExpr))
	{
		const FromExpr *fe = (const FromExpr *) jtnode;
		int			total = 0;
		ListCell   *lc;

		foreach(lc, fe->fromlist)
		{
			total += pg_yaap_count_effective_from_rels(
				q, (const Node *) lfirst(lc), depth + 1);
			if (total > 1)
				return 2;
		}
		return total;
	}
	if (IsA(jtnode, JoinExpr))
	{
		const JoinExpr *je = (const JoinExpr *) jtnode;
		int			total = pg_yaap_count_effective_from_rels(q, je->larg, depth + 1);

		if (total > 1)
			return 2;
		total += pg_yaap_count_effective_from_rels(q, je->rarg, depth + 1);
		return total > 1 ? 2 : total;
	}
	return 1;
}

static bool
pg_yaap_jointree_refs_level0_cte(const Query *q,
								 const Bitmapset *from_rtes,
								 const char *ctename)
{
	int			rti = -1;

	if (q == NULL || ctename == NULL || bms_is_empty(from_rtes))
		return false;
	while ((rti = bms_next_member(from_rtes, rti)) >= 0)
	{
		const RangeTblEntry *rte;

		if (rti <= 0 || rti > list_length(q->rtable))
			continue;
		rte = rt_fetch(rti, q->rtable);
		if (rte != NULL &&
			rte->rtekind == RTE_CTE &&
			rte->ctelevelsup == 0 &&
			!rte->self_reference &&
			rte->ctename != NULL &&
			strcmp(rte->ctename, ctename) == 0)
			return true;
	}
	return false;
}

typedef struct YaapInlineSubqConstCtx
{
	Query	   *query;
	Bitmapset  *pullup_rtes;
	int			sublevels_up;
} YaapInlineSubqConstCtx;

static Node *
pg_yaap_inline_subq_const_mutator(Node *node, void *context)
{
	YaapInlineSubqConstCtx *ictx = (YaapInlineSubqConstCtx *) context;

	if (node == NULL)
		return NULL;
	if (IsA(node, Var))
	{
		Var		   *v = (Var *) node;

		if (v->varlevelsup == (Index) ictx->sublevels_up &&
			v->varattno > 0 &&
			bms_is_empty(v->varnullingrels) &&
			bms_is_member(v->varno, ictx->pullup_rtes))
		{
			RangeTblEntry *rte = rt_fetch(v->varno, ictx->query->rtable);

			if (rte != NULL && rte->rtekind == RTE_SUBQUERY && rte->subquery != NULL &&
				v->varattno <= list_length(rte->subquery->targetList))
			{
				TargetEntry *tle = list_nth_node(TargetEntry,
												 rte->subquery->targetList,
												 v->varattno - 1);

				if (tle != NULL && tle->expr != NULL && IsA(tle->expr, Const))
					return (Node *) copyObject(tle->expr);
			}
		}
		return (Node *) copyObject(v);
	}
	if (IsA(node, Query))
	{
		Node	   *res;

		ictx->sublevels_up++;
		res = (Node *) query_tree_mutator((Query *) node,
										  pg_yaap_inline_subq_const_mutator,
										  context,
										  QTW_DONT_COPY_QUERY);
		ictx->sublevels_up--;
		return res;
	}
	return expression_tree_mutator(node, pg_yaap_inline_subq_const_mutator, context);
}

static void
pg_yaap_inline_pulled_up_subquery_consts(Query *q)
{
	Bitmapset  *nonnullable_rtes = NULL;
	Bitmapset  *pullup_rtes = NULL;
	int			rtindex = -1;

	if (q == NULL || q->jointree == NULL)
		return;
	pg_yaap_collect_nonnullable_rtindexes((Node *) q->jointree, &nonnullable_rtes);
	while ((rtindex = bms_next_member(nonnullable_rtes, rtindex)) >= 0)
	{
		RangeTblEntry *rte;

		if (rtindex <= 0 || rtindex > list_length(q->rtable))
			continue;
		rte = rt_fetch(rtindex, q->rtable);
		if (rte != NULL && rte->rtekind == RTE_SUBQUERY &&
			!rte->security_barrier &&
			pg_yaap_is_simple_pullup_subquery(rte->subquery))
		{
			pg_yaap_inline_pulled_up_subquery_consts(rte->subquery);
			rte->subquery->targetList = (List *) eval_const_expressions(
				NULL, (Node *) rte->subquery->targetList);
			pullup_rtes = bms_add_member(pullup_rtes, rtindex);
		}
	}
	if (!bms_is_empty(pullup_rtes))
	{
		YaapInlineSubqConstCtx ictx;

		ictx.query = q;
		ictx.pullup_rtes = pullup_rtes;
		ictx.sublevels_up = 0;
		q->targetList = (List *) pg_yaap_inline_subq_const_mutator((Node *) q->targetList, &ictx);
		q->jointree = (FromExpr *) pg_yaap_inline_subq_const_mutator((Node *) q->jointree, &ictx);
		if (q->havingQual != NULL)
			q->havingQual = pg_yaap_inline_subq_const_mutator(q->havingQual, &ictx);
		if (q->limitOffset != NULL)
			q->limitOffset = pg_yaap_inline_subq_const_mutator(q->limitOffset, &ictx);
		if (q->limitCount != NULL)
			q->limitCount = pg_yaap_inline_subq_const_mutator(q->limitCount, &ictx);
	}
}

static void
pg_yaap_eval_const_jointree_quals(Node *jtnode)
{
	if (jtnode == NULL)
		return;
	if (IsA(jtnode, FromExpr))
	{
		FromExpr   *fe = (FromExpr *) jtnode;
		ListCell   *lc;

		if (fe->quals != NULL)
			fe->quals = eval_const_expressions(NULL, fe->quals);
		foreach(lc, fe->fromlist)
			pg_yaap_eval_const_jointree_quals((Node *) lfirst(lc));
	}
	else if (IsA(jtnode, JoinExpr))
	{
		JoinExpr   *je = (JoinExpr *) jtnode;

		if (je->quals != NULL)
			je->quals = eval_const_expressions(NULL, je->quals);
		pg_yaap_eval_const_jointree_quals(je->larg);
		pg_yaap_eval_const_jointree_quals(je->rarg);
	}
}

static void
pg_yaap_prune_jointree_const_false_quals(Node *jtnode)
{
	if (jtnode == NULL)
		return;
	if (IsA(jtnode, FromExpr))
	{
		FromExpr   *fe = (FromExpr *) jtnode;
		ListCell   *lc;

		fe->quals = pg_yaap_prune_const_false_quals(fe->quals);
		foreach(lc, fe->fromlist)
			pg_yaap_prune_jointree_const_false_quals((Node *) lfirst(lc));
	}
	else if (IsA(jtnode, JoinExpr))
	{
		JoinExpr   *je = (JoinExpr *) jtnode;

		je->quals = pg_yaap_prune_const_false_quals(je->quals);
		pg_yaap_prune_jointree_const_false_quals(je->larg);
		pg_yaap_prune_jointree_const_false_quals(je->rarg);
	}
}

static bool
pg_yaap_flatten_permissions_walker(Node *node, void *context)
{
	YaapPermissionFlattenContext *ctx = (YaapPermissionFlattenContext *) context;

	if (node == NULL)
		return false;
	if (IsA(node, Query))
	{
		Query	   *query = (Query *) node;
		Query	   * volatile walk_query = query;
		List	   * volatile saved_rteperminfos = ctx->current_rteperminfos;
		Query	   * volatile saved_query = ctx->current_query;
		Bitmapset  * volatile saved_from_rtes = ctx->current_from_rtes;
		Bitmapset  * volatile this_from_rtes = NULL;
		volatile int saved_level = ctx->query_level;
		volatile bool saved_enclosing_false = ctx->enclosing_singleton_const_false;
		volatile bool saved_inherit_false = ctx->inherit_singleton_const_false;
		const bool	inherited_singleton_false = saved_inherit_false;
		volatile bool this_singleton_const_false = false;
		MemoryContext volatile saved_cxt = CurrentMemoryContext;
		MemoryContext volatile tmp_cxt = NULL;
		ResourceOwner volatile saved_resowner = CurrentResourceOwner;
		ResourceOwner volatile tmp_resowner = NULL;
		volatile bool stop = false;

		ctx->inherit_singleton_const_false = false;

		/*
		 * Match PostgreSQL's planner order (preprocess_expression ->
		 * eval_const_expressions + const_qual_eval before SS_process_sublinks,
		 * followed by set_base_rel_sizes -> restriction_is_always_false):
		 *  - At any planned query level, dead SubLinks inside strict-NULL
		 *    calls, dead CASE/boolean branches, or const-false/NULL top-level
		 *    AND quals are pruned before flattening rangetable/permInfos.
		 *  - Conversely, when a query's FromExpr reduces to a single relation
		 *    and has a top-level constant-FALSE/NULL qual, PostgreSQL's
		 *    set_rel_size marks that sole relation dummy before calling
		 *    set_subquery_pathlist, so an unpulled RTE_SUBQUERY (or inlined
		 *    single-ref unpulled CTE) is flattened unplanned without running
		 *    eval_const_expressions inside its body.
		 */
		if (!ctx->unplanned_subquery &&
			(query->hasSubLinks ||
			 ctx->rtable == NULL ||
			 query->cteList != NIL ||
			 pg_yaap_query_has_rte_subquery(query)))
		{
			PG_TRY();
			{
				Query *qcopy;

				tmp_cxt = AllocSetContextCreate(saved_cxt,
												"yaap_perm_sublink_fold",
												ALLOCSET_SMALL_SIZES);
				tmp_resowner = ResourceOwnerCreate(saved_resowner,
												   "yaap_perm_sublink_fold");
				CurrentResourceOwner = tmp_resowner;
				MemoryContextSwitchTo(tmp_cxt);
				qcopy = copyObject(query);
				pg_yaap_inline_pulled_up_subquery_consts(qcopy);
				qcopy->targetList = (List *) eval_const_expressions(NULL, (Node *) qcopy->targetList);
				if (qcopy->jointree != NULL)
				{
					pg_yaap_eval_const_jointree_quals((Node *) qcopy->jointree);
					pg_yaap_prune_jointree_const_false_quals((Node *) qcopy->jointree);
				}
				if (qcopy->havingQual != NULL)
				{
					qcopy->havingQual = eval_const_expressions(NULL, qcopy->havingQual);
					qcopy->havingQual = pg_yaap_prune_const_false_quals(qcopy->havingQual);
				}
				if (qcopy->limitOffset != NULL)
					qcopy->limitOffset = eval_const_expressions(NULL, qcopy->limitOffset);
				if (qcopy->limitCount != NULL)
					qcopy->limitCount = eval_const_expressions(NULL, qcopy->limitCount);
				MemoryContextSwitchTo(saved_cxt);
				CurrentResourceOwner = saved_resowner;
				ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_BEFORE_LOCKS, false, false);
				ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_LOCKS, false, false);
				ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_AFTER_LOCKS, false, false);
				ResourceOwnerDelete(tmp_resowner);
				tmp_resowner = NULL;
				walk_query = qcopy;
			}
			PG_CATCH();
			{
				const int errcode_val = geterrcode();
				const bool rethrow_err =
					(errcode_val == ERRCODE_QUERY_CANCELED ||
					 errcode_val == ERRCODE_ADMIN_SHUTDOWN ||
					 errcode_val == ERRCODE_OUT_OF_MEMORY);

				ctx->inherit_singleton_const_false = saved_inherit_false;
				CurrentResourceOwner = saved_resowner;
				MemoryContextSwitchTo(saved_cxt);
				if (!rethrow_err)
					FlushErrorState();
				if (tmp_resowner != NULL)
				{
					ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_BEFORE_LOCKS, false, false);
					ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_LOCKS, false, false);
					ResourceOwnerRelease(tmp_resowner, RESOURCE_RELEASE_AFTER_LOCKS, false, false);
					ResourceOwnerDelete(tmp_resowner);
					tmp_resowner = NULL;
				}
				if (tmp_cxt != NULL)
				{
					MemoryContextDelete(tmp_cxt);
					tmp_cxt = NULL;
				}
				if (rethrow_err)
				{
					if (!ctx->capture_rethrow)
						PG_RE_THROW();
					MemoryContextSwitchTo(TopMemoryContext);
					ctx->rethrow_edata = CopyErrorData();
					MemoryContextSwitchTo(saved_cxt);
					FlushErrorState();
					ctx->eval_const_error = true;
					return true;
				}
				ctx->eval_const_error = true;
				return true;
			}
			PG_END_TRY();
		}

		if (walk_query->jointree != NULL)
		{
			Bitmapset  *local_from_rtes = NULL;

			pg_yaap_collect_all_jointree_rtindexes(
				(const Node *) walk_query->jointree, &local_from_rtes);
			this_from_rtes = local_from_rtes;
		}

		if (!ctx->unplanned_subquery &&
			walk_query->setOperations == NULL &&
			walk_query->jointree != NULL &&
			(inherited_singleton_false ||
			 pg_yaap_quals_have_const_false_or_null(walk_query->jointree->quals)) &&
			pg_yaap_count_effective_from_rels(
				walk_query, (const Node *) walk_query->jointree, 0) == 1)
		{
			this_singleton_const_false = true;
		}

		ctx->current_rteperminfos = walk_query->rteperminfos;
		ctx->current_query = walk_query;
		ctx->current_from_rtes = this_from_rtes;
		ctx->query_level++;
		ctx->enclosing_singleton_const_false = this_singleton_const_false;
		PG_TRY();
		{
			stop = query_tree_walker(walk_query, pg_yaap_flatten_permissions_walker, context,
									 QTW_EXAMINE_RTES_BEFORE |
									 QTW_IGNORE_RT_SUBQUERIES |
									 QTW_IGNORE_CTE_SUBQUERIES);
			if (!stop && walk_query->cteList != NIL)
			{
				ListCell   *clc;

				foreach(clc, walk_query->cteList)
				{
					CommonTableExpr *cte = lfirst_node(CommonTableExpr, clc);
					volatile bool saved_unplanned = ctx->unplanned_subquery;
					volatile bool saved_cte_inherit = ctx->inherit_singleton_const_false;
					bool		cte_unplanned = false;
					bool		cte_inherit_false = false;

					if (cte == NULL || cte->ctequery == NULL)
						continue;
					if (this_singleton_const_false &&
						!cte->cterecursive &&
						cte->ctematerialized != CTEMaterializeAlways &&
						cte->cterefcount == 1 &&
						IsA(cte->ctequery, Query) &&
						pg_yaap_jointree_refs_level0_cte(
							walk_query, this_from_rtes, cte->ctename))
					{
						if (!pg_yaap_is_simple_pullup_subquery((const Query *) cte->ctequery))
							cte_unplanned = true;
						else
							cte_inherit_false = true;
					}
					if (cte_unplanned)
						ctx->unplanned_subquery = true;
					ctx->inherit_singleton_const_false = cte_inherit_false;
					PG_TRY();
					{
						stop = pg_yaap_flatten_permissions_walker(cte->ctequery, context);
					}
					PG_CATCH();
					{
						ctx->unplanned_subquery = saved_unplanned;
						ctx->inherit_singleton_const_false = saved_cte_inherit;
						PG_RE_THROW();
					}
					PG_END_TRY();
					ctx->unplanned_subquery = saved_unplanned;
					ctx->inherit_singleton_const_false = saved_cte_inherit;
					if (stop)
						break;
				}
			}
		}
		PG_CATCH();
		{
			ctx->inherit_singleton_const_false = saved_inherit_false;
			ctx->enclosing_singleton_const_false = saved_enclosing_false;
			ctx->current_from_rtes = saved_from_rtes;
			ctx->current_query = saved_query;
			ctx->current_rteperminfos = saved_rteperminfos;
			ctx->query_level = saved_level;
			if (this_from_rtes != NULL)
				bms_free(this_from_rtes);
			if (tmp_cxt != NULL)
				MemoryContextDelete(tmp_cxt);
			PG_RE_THROW();
		}
		PG_END_TRY();
		ctx->inherit_singleton_const_false = saved_inherit_false;
		ctx->enclosing_singleton_const_false = saved_enclosing_false;
		ctx->current_from_rtes = saved_from_rtes;
		ctx->current_query = saved_query;
		ctx->current_rteperminfos = saved_rteperminfos;
		ctx->query_level = saved_level;
		if (this_from_rtes != NULL)
			bms_free(this_from_rtes);
		if (tmp_cxt != NULL)
			MemoryContextDelete(tmp_cxt);
		return stop;
	}
	if (IsA(node, RangeTblEntry))
	{
		RangeTblEntry *rte = (RangeTblEntry *) node;

		if (ctx->rtable != NULL &&
			ctx->permInfos != NULL &&
			ctx->query_level > 1 &&
			rte->perminfoindex > 0 &&
			rte->perminfoindex <= (Index) list_length(ctx->current_rteperminfos))
		{
			RTEPermissionInfo *perminfo = list_nth_node(RTEPermissionInfo,
														ctx->current_rteperminfos,
														rte->perminfoindex - 1);
			RangeTblEntry  *flat_rte = copyObject(rte);
			RTEPermissionInfo *flat_perminfo = copyObject(perminfo);

			/* Only the permission check reads the appended entries: drop the
			 * sub-structure so the plan does not carry a second copy of every
			 * subquery (same as PostgreSQL's flat rangetable). */
			flat_rte->subquery = NULL;
			flat_rte->joinaliasvars = NIL;
			flat_rte->joinleftcols = NIL;
			flat_rte->joinrightcols = NIL;
			flat_rte->join_using_alias = NULL;
			flat_rte->functions = NIL;
			flat_rte->tablefunc = NULL;
			flat_rte->values_lists = NIL;
			flat_rte->coltypes = NIL;
			flat_rte->coltypmods = NIL;
			flat_rte->colcollations = NIL;
			flat_rte->securityQuals = NIL;
			*ctx->rtable = lappend(*ctx->rtable, flat_rte);
			flat_rte->perminfoindex = list_length(*ctx->permInfos) + 1;
			*ctx->permInfos = lappend(*ctx->permInfos, flat_perminfo);
		}
		if (rte->rtekind == RTE_SUBQUERY && rte->subquery != NULL)
		{
			volatile bool saved_unplanned = ctx->unplanned_subquery;
			volatile bool saved_subq_inherit = ctx->inherit_singleton_const_false;
			volatile bool stop = false;
			bool		subq_in_from = false;

			if (ctx->enclosing_singleton_const_false)
				subq_in_from = pg_yaap_rte_is_in_from(
					ctx->current_query, ctx->current_from_rtes, rte);

			if (ctx->enclosing_singleton_const_false && subq_in_from)
			{
				if (rte->security_barrier ||
					!pg_yaap_is_simple_pullup_subquery(rte->subquery))
					ctx->unplanned_subquery = true;
				else
					ctx->inherit_singleton_const_false = true;
			}
			else
			{
				ctx->inherit_singleton_const_false = false;
			}
			PG_TRY();
			{
				stop = pg_yaap_flatten_permissions_walker(
					(Node *) rte->subquery, context);
			}
			PG_CATCH();
			{
				ctx->unplanned_subquery = saved_unplanned;
				ctx->inherit_singleton_const_false = saved_subq_inherit;
				PG_RE_THROW();
			}
			PG_END_TRY();
			ctx->unplanned_subquery = saved_unplanned;
			ctx->inherit_singleton_const_false = saved_subq_inherit;
			return stop;
		}
		return false;
	}
	if (IsA(node, SubLink))
	{
		SubLink	   *sublink = (SubLink *) node;
		volatile bool saved_enclosing_false = ctx->enclosing_singleton_const_false;
		volatile bool saved_sublink_inherit = ctx->inherit_singleton_const_false;
		volatile bool stop = false;

		ctx->enclosing_singleton_const_false = false;
		ctx->inherit_singleton_const_false = false;
		PG_TRY();
		{
			if (sublink->testexpr != NULL &&
				pg_yaap_flatten_permissions_walker(sublink->testexpr, context))
				stop = true;
			else if (sublink->subselect != NULL &&
					 pg_yaap_flatten_permissions_walker(sublink->subselect, context))
				stop = true;
		}
		PG_CATCH();
		{
			ctx->enclosing_singleton_const_false = saved_enclosing_false;
			ctx->inherit_singleton_const_false = saved_sublink_inherit;
			PG_RE_THROW();
		}
		PG_END_TRY();
		ctx->enclosing_singleton_const_false = saved_enclosing_false;
		ctx->inherit_singleton_const_false = saved_sublink_inherit;
		return stop;
	}
	return expression_tree_walker(node, pg_yaap_flatten_permissions_walker, context);
}

static void
pg_yaap_flatten_subquery_permissions(Query *parse, PlannedStmt *result)
{
	YaapPermissionFlattenContext ctx;

	memset(&ctx, 0, sizeof(ctx));
	ctx.rtable = &result->rtable;
	ctx.permInfos = &result->permInfos;
	ctx.current_rteperminfos = NIL;
	pg_yaap_flatten_permissions_walker((Node *) parse, &ctx);
}

bool
pg_yaap_verify_plan_time_const_eval(Query *parse, ErrorData **out_rethrow_edata)
{
	YaapPermissionFlattenContext ctx;

	if (out_rethrow_edata != NULL)
		*out_rethrow_edata = NULL;
	if (parse == NULL)
		return true;
	memset(&ctx, 0, sizeof(ctx));
	ctx.current_rteperminfos = NIL;
	ctx.capture_rethrow = (out_rethrow_edata != NULL);
	(void) pg_yaap_flatten_permissions_walker((Node *) parse, &ctx);
	if (ctx.rethrow_edata != NULL && out_rethrow_edata != NULL)
		*out_rethrow_edata = ctx.rethrow_edata;
	return !ctx.eval_const_error;
}

static PlannedStmt *
pg_yaap_build_plannedstmt(Query *parse, uint64 plan_id)
{
	PlannedStmt *result = makeNode(PlannedStmt);
	CustomScan *plan = makeNode(CustomScan);
	YaapPlanTagNode *tag = (YaapPlanTagNode *) newNode(sizeof(YaapPlanTagNode), T_ExtensibleNode);

	tag->ext.extnodename = "YaapPlanTag";
	tag->plan_id = plan_id;

	result->commandType = parse->commandType;
	result->queryId = parse->queryId;
	pg_yaap_compat_init_plannedstmt_fields(result);
	result->hasReturning = (parse->returningList != NIL);
	result->hasModifyingCTE = parse->hasModifyingCTE;
	result->canSetTag = parse->canSetTag;
	result->transientPlan = false;
	result->dependsOnRole = false;
	result->parallelModeNeeded = false;
	result->jitFlags = pg_yaap_forced_jit_flags();
	plan->scan.scanrelid = 0;
	/* The standard CustomScan initializer expects INDEX_VAR references into
	 * custom_scan_tlist. Omit resjunk sort/group entries here so InitPlan
	 * leaves es_junkFilter NULL and ps_ResultTupleDesc matches queryDesc->tupDesc
	 * when standard_ExecutorRun drives yaap_plan_exec_custom_scan. */
	plan->custom_scan_tlist = NIL;
	{
		ListCell *lc;
		int attno = 0;

		foreach(lc, parse->targetList)
		{
			TargetEntry *source = (TargetEntry *) lfirst(lc);
			TargetEntry *scan_tle;
			TargetEntry *target;
			Expr *expr = source->expr;

			if (source->resjunk)
				continue;
			attno++;
			scan_tle = copyObject(source);
			scan_tle->resno = (AttrNumber) attno;
			plan->custom_scan_tlist = lappend(plan->custom_scan_tlist, scan_tle);

			target = copyObject(source);
			target->resno = (AttrNumber) attno;
			target->expr = (Expr *) makeVar(INDEX_VAR, attno,
				exprType((Node *) expr), exprTypmod((Node *) expr),
				exprCollation((Node *) expr), 0);
			plan->scan.plan.targetlist = lappend(plan->scan.plan.targetlist, target);
		}
	}
	plan->scan.plan.qual = NIL;
	plan->scan.plan.lefttree = NULL;
	plan->scan.plan.righttree = NULL;
	plan->scan.plan.initPlan = NIL;
	plan->scan.plan.extParam = NULL;
	plan->scan.plan.allParam = NULL;
	plan->scan.plan.parallel_aware = false;
	plan->scan.plan.parallel_safe = false;
	plan->scan.plan.async_capable = false;
	plan->scan.plan.total_cost = 1.0;
	plan->scan.plan.plan_rows = 1.0;
	plan->scan.plan.plan_width = list_length(parse->targetList);
	plan->flags = 0;
	plan->custom_plans = NIL;
	plan->custom_exprs = NIL;
	plan->custom_private = list_make1(tag);
	plan->custom_relids = NULL;
	plan->methods = &yaap_plan_scan_methods;
	result->planTree = &plan->scan.plan;
	result->partPruneInfos = NIL;
	result->rtable = copyObject(parse->rtable);
	result->unprunableRelids = NULL;
	result->permInfos = copyObject(parse->rteperminfos);
	pg_yaap_flatten_subquery_permissions(parse, result);
	result->resultRelations = NIL;
	result->appendRelations = NIL;
	result->subplans = NIL;
	result->rewindPlanIDs = NULL;
	result->rowMarks = copyObject(parse->rowMarks);
	result->relationOids = NIL;
	result->invalItems = NIL;
	result->paramExecTypes = NIL;
	result->utilityStmt = NULL;
	result->stmt_location = parse->stmt_location;
	result->stmt_len = parse->stmt_len;

	return result;
}

static void
pg_yaap_ExecutorStart(QueryDesc *queryDesc, int eflags)
{
	PgYaapQueryState *state;
	void *optimizer_bundle = queryDesc != NULL && queryDesc->plannedstmt != NULL ?
		pg_yaap_lookup_optimizer_plan(queryDesc->plannedstmt) : NULL;
	bool optimizer_only = queryDesc != NULL &&
		queryDesc->plannedstmt != NULL &&
		optimizer_bundle != NULL &&
		pg_yaap_plannedstmt_has_targetlist(queryDesc->plannedstmt);
	Plan *plan = queryDesc != NULL && queryDesc->plannedstmt != NULL ?
		queryDesc->plannedstmt->planTree : NULL;

	if (prev_ExecutorStart)
		prev_ExecutorStart(queryDesc, eflags);
	else
		standard_ExecutorStart(queryDesc, eflags);


	if (!pg_yaap_enabled && !optimizer_only)
		return;

	if (pg_yaap_trace_hooks)
		elog(LOG,
			 "pg_yaap: ExecutorStart pid=%d parallel_worker=%s root=%s nodeTag=%d",
			 MyProcPid,
			 IsParallelWorker() ? "on" : "off",
			 pg_yaap_plan_node_name(plan),
			 plan != NULL ? (int) nodeTag(plan) : -1);

	if (IsParallelWorker())
		return;

	if (optimizer_only &&
		(eflags & (EXEC_FLAG_BACKWARD | EXEC_FLAG_REWIND | EXEC_FLAG_MARK)) != 0)
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("pg_yaap: backward scan, rewind, and mark/restore are not supported")));

	if (optimizer_only && (eflags & EXEC_FLAG_EXPLAIN_ONLY) != 0)
		return;

	state = pg_yaap_try_build_query_state(queryDesc, eflags);
	if (state == NULL)
	{
		if (!optimizer_only)
			return;
		ereport(ERROR, (errmsg("pg_yaap: optimizer-only query state admission failed")));
	}
	PG_TRY();
	{
		pg_yaap_jit_check_required_or_error();
	}
	PG_CATCH();
	{
		pg_yaap_close_query_state(state);
		PG_RE_THROW();
	}
	PG_END_TRY();
	if (pg_yaap_initialize_plan(queryDesc, state))
	{
		pg_yaap_jit_warn_once_if_unavailable();
		pg_yaap_register_state(queryDesc, state);
	}
	else
	{
		pg_yaap_close_query_state(state);
		if (!optimizer_only)
			return;
		ereport(ERROR, (errmsg("pg_yaap: optimizer-only plan initialization returned false")));
	}
}

typedef struct YaapCountingReceiver
{
	DestReceiver receiver;
	DestReceiver *target;
	uint64 rows;
} YaapCountingReceiver;

static bool
yaap_receive_slot(TupleTableSlot *slot, DestReceiver *dest)
{
	YaapCountingReceiver *receiver = (YaapCountingReceiver *) dest;
	bool accepted = receiver->target->receiveSlot(slot, receiver->target);
	if (accepted)
		receiver->rows++;
	return accepted;
}

static void
yaap_receiver_start(DestReceiver *dest, int operation, TupleDesc tupdesc)
{
	YaapCountingReceiver *receiver = (YaapCountingReceiver *) dest;
	receiver->target->rStartup(receiver->target, operation, tupdesc);
}

static void
yaap_receiver_shutdown(DestReceiver *dest)
{
	YaapCountingReceiver *receiver = (YaapCountingReceiver *) dest;
	receiver->target->rShutdown(receiver->target);
}

static void
pg_yaap_ExecutorRun_inner(QueryDesc *queryDesc,
						  PgYaapQueryState *state,
						  ScanDirection direction,
						  uint64 count)
{
	if (state != NULL)
	{
		DestReceiver *original = queryDesc->dest;
		Instrumentation *instrument = queryDesc->planstate->instrument;
		YaapScanState *scan;
		YaapCountingReceiver receiver = {{0}, original, 0};
		MemoryContext oldcontext;

		Assert(IsA(queryDesc->planstate, CustomScanState) &&
			   ((CustomScanState *) queryDesc->planstate)->methods == &yaap_plan_exec_methods);
		scan = (YaapScanState *) queryDesc->planstate;

		/*
		 * When an earlier extension (e.g. pg_stat_statements, auto_explain,
		 * pgaudit) installed an ExecutorRun_hook before pg_yaap, chain through
		 * prev_ExecutorRun so its nested-level, timing, and row accounting see
		 * this execution; standard_ExecutorRun at the bottom of the chain
		 * pulls tuples through yaap_plan_exec_custom_scan.
		 */
		if (prev_ExecutorRun != NULL)
		{
			scan->active_query_desc = queryDesc;
			scan->active_yaap_state = state;
			scan->allow_standard_exec = true;
			PG_TRY();
			{
				prev_ExecutorRun(queryDesc, direction, count);
			}
			PG_CATCH();
			{
				scan->allow_standard_exec = false;
				scan->active_query_desc = NULL;
				scan->active_yaap_state = NULL;
				PG_RE_THROW();
			}
			PG_END_TRY();
			scan->allow_standard_exec = false;
			scan->active_query_desc = NULL;
			scan->active_yaap_state = NULL;
			return;
		}

		oldcontext = MemoryContextSwitchTo(queryDesc->estate->es_query_cxt);
		receiver.receiver.receiveSlot = yaap_receive_slot;
		receiver.receiver.rStartup = yaap_receiver_start;
		receiver.receiver.rShutdown = yaap_receiver_shutdown;
		receiver.receiver.mydest = original->mydest;
		queryDesc->estate->es_processed = 0;
		PG_TRY();
		{
			if (queryDesc->totaltime != NULL)
				InstrStartNode(queryDesc->totaltime);
			if (instrument != NULL && direction != NoMovementScanDirection)
				InstrStartNode(instrument);

			/* A bounded portal materializes the entire result on its first call,
			 * spilling to disk beyond work_mem, to preserve its position across calls.
			 * An unbounded first call keeps the direct, no-extra-copy path. */
			if (direction != NoMovementScanDirection && count > 0 && scan->store == NULL)
			{
				DestReceiver *store_receiver;
				scan->store = tuplestore_begin_heap(false, false, work_mem);
				store_receiver = CreateTuplestoreDestReceiver();
				SetTuplestoreDestReceiverParams(store_receiver, scan->store,
					queryDesc->estate->es_query_cxt, false, NULL, NULL);
				queryDesc->dest = store_receiver;
				PG_TRY();
				{
					const char *stats;

					if (!pg_yaap_execute_query(queryDesc, state, direction, 0))
						ereport(ERROR, (errmsg("pg_yaap: pipeline execution failed")));
					stats = pg_yaap_get_explain_stats(state);
					if (stats != NULL)
						scan->explain_analyze_stats =
							MemoryContextStrdup(queryDesc->estate->es_query_cxt, stats);
				}
				PG_CATCH();
				{
					queryDesc->dest = original;
					store_receiver->rDestroy(store_receiver);
					PG_RE_THROW();
				}
				PG_END_TRY();
				queryDesc->dest = original;
				store_receiver->rDestroy(store_receiver);
			}
			if (scan->store != NULL)
			{
				original->rStartup(original, queryDesc->operation, queryDesc->tupDesc);
				if (direction != NoMovementScanDirection)
				{
					if (scan->slot == NULL)
						scan->slot = MakeSingleTupleTableSlot(queryDesc->tupDesc, &TTSOpsMinimalTuple);
					while ((count == 0 || receiver.rows < count) &&
						   tuplestore_gettupleslot(scan->store, true, false, scan->slot))
					{
						CHECK_FOR_INTERRUPTS();
						if (!yaap_receive_slot(scan->slot, &receiver.receiver))
							break;
						ExecClearTuple(scan->slot);
					}
					ExecClearTuple(scan->slot);
				}
				original->rShutdown(original);
			}
			else if (direction == NoMovementScanDirection)
			{
				original->rStartup(original, queryDesc->operation, queryDesc->tupDesc);
				original->rShutdown(original);
			}
			else
			{
				const char *stats;

				queryDesc->dest = &receiver.receiver;
				if (!pg_yaap_execute_query(queryDesc, state, direction, count))
					ereport(ERROR, (errmsg("pg_yaap: pipeline execution failed")));
				stats = pg_yaap_get_explain_stats(state);
				if (stats != NULL)
					scan->explain_analyze_stats =
						MemoryContextStrdup(queryDesc->estate->es_query_cxt, stats);
			}
			if (instrument != NULL && direction != NoMovementScanDirection)
				InstrStopNode(instrument, (double) receiver.rows);
			queryDesc->estate->es_processed = receiver.rows;
			queryDesc->estate->es_total_processed += receiver.rows;
			if (queryDesc->totaltime != NULL)
				InstrStopNode(queryDesc->totaltime, (double) receiver.rows);
		}
		PG_CATCH();
		{
			queryDesc->dest = original;
			MemoryContextSwitchTo(oldcontext);
			PG_RE_THROW();
		}
		PG_END_TRY();
		queryDesc->dest = original;
		MemoryContextSwitchTo(oldcontext);
		return;
	}

	if (prev_ExecutorRun)
		prev_ExecutorRun(queryDesc, direction, count);
	else
		standard_ExecutorRun(queryDesc, direction, count);
}

static bool
pg_yaap_is_bare_result_driver_plan(const PlannedStmt *pstmt)
{
	ListCell   *lc;

	if (pstmt == NULL ||
		pstmt->commandType != CMD_SELECT ||
		pstmt->planTree == NULL ||
		!IsA(pstmt->planTree, Result) ||
		pstmt->planTree->lefttree != NULL ||
		pstmt->planTree->righttree != NULL ||
		pstmt->planTree->initPlan != NIL ||
		pstmt->subplans != NIL)
		return false;

	foreach(lc, pstmt->rtable)
	{
		const RangeTblEntry *rte = lfirst_node(RangeTblEntry, lc);

		if (rte != NULL && rte->rtekind != RTE_RESULT)
			return false;
	}
	return true;
}

static void
pg_yaap_ExecutorRun(QueryDesc *queryDesc, ScanDirection direction, uint64 count)
{
	PgYaapQueryState *state = pg_yaap_lookup_state(queryDesc);
	volatile bool block_nested_yaap;

	if (IsParallelWorker())
	{
		if (prev_ExecutorRun)
			prev_ExecutorRun(queryDesc, direction, count);
		else
			standard_ExecutorRun(queryDesc, direction, count);
		return;
	}

	if (state != NULL && direction != ForwardScanDirection && direction != NoMovementScanDirection)
		ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED), errmsg("pg_yaap: only forward scan direction is supported")));

	/*
	 * Block recursive pg_yaap planner/EXPLAIN takeover while an active YAAP
	 * query or any table-scanning / subplan-bearing PostgreSQL query is
	 * executing (e.g. per-row SQL functions, pg_get_viewdef, or catalog view
	 * helpers), while still allowing top-level table-free driver calls such as
	 * `SELECT my_spi_procedure()` (a bare Result node whose rtable only holds
	 * RTE_RESULT) to plan and execute inner OLAP SPI queries through pg_yaap.
	 */
	block_nested_yaap =
		state != NULL ||
		IsInParallelMode() ||
		queryDesc == NULL ||
		!pg_yaap_is_bare_result_driver_plan(queryDesc->plannedstmt);

	if (block_nested_yaap)
		pg_yaap_executor_nesting++;
	PG_TRY();
	{
		pg_yaap_ExecutorRun_inner(queryDesc, state, direction, count);
	}
	PG_CATCH();
	{
		if (block_nested_yaap)
			pg_yaap_executor_nesting--;
		PG_RE_THROW();
	}
	PG_END_TRY();
	if (block_nested_yaap)
		pg_yaap_executor_nesting--;
}

static void
pg_yaap_ExecutorFinish(QueryDesc *queryDesc)
{
	PgYaapQueryState *state;
	volatile bool block_nested_yaap;

	if (IsParallelWorker())
	{
		if (prev_ExecutorFinish)
			prev_ExecutorFinish(queryDesc);
		else
			standard_ExecutorFinish(queryDesc);
		return;
	}

	state = pg_yaap_lookup_state(queryDesc);
	block_nested_yaap =
		state != NULL ||
		IsInParallelMode() ||
		queryDesc == NULL ||
		!pg_yaap_is_bare_result_driver_plan(queryDesc->plannedstmt);

	if (block_nested_yaap)
		pg_yaap_executor_nesting++;
	PG_TRY();
	{
		if (prev_ExecutorFinish)
			prev_ExecutorFinish(queryDesc);
		else
			standard_ExecutorFinish(queryDesc);
	}
	PG_CATCH();
	{
		if (block_nested_yaap)
			pg_yaap_executor_nesting--;
		PG_RE_THROW();
	}
	PG_END_TRY();
	if (block_nested_yaap)
		pg_yaap_executor_nesting--;
}

static void
pg_yaap_ExecutorEnd(QueryDesc *queryDesc)
{
	PgYaapQueryState *state = pg_yaap_lookup_state(queryDesc);
	if (IsParallelWorker())
	{
		if (prev_ExecutorEnd)
			prev_ExecutorEnd(queryDesc);
		else
			standard_ExecutorEnd(queryDesc);
		return;
	}

	pg_yaap_unregister_state(queryDesc);
	if (state != NULL)
		pg_yaap_close_query_state(state);

	if (prev_ExecutorEnd)
		prev_ExecutorEnd(queryDesc);
	else
		standard_ExecutorEnd(queryDesc);
}
