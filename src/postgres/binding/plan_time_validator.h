#ifndef PG_YAAP_PLAN_TIME_VALIDATOR_H
#define PG_YAAP_PLAN_TIME_VALIDATOR_H

#include "postgres.h"
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"
#include "utils/elog.h"

#ifdef __cplusplus
extern "C" {
#endif

void pg_yaap_flatten_subquery_permissions(Query *parse, PlannedStmt *result);
bool pg_yaap_verify_plan_time_const_eval(Query *parse, ErrorData **out_rethrow_edata);

#ifdef __cplusplus
}
#endif

#endif
