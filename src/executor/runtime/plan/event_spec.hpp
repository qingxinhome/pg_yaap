#pragma once

/*
 * runtime/plan/event_spec.hpp
 *
 * Explicit compiled Event DAG node descriptor packed inside CompiledPlanImage.
 */

#include <cstdint>
#include <type_traits>

#include "plan/compiled_plan_arena.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/plan/pipeline_spec.hpp"

namespace pg_yaap::pipeline {

/* Explicit compiled Event DAG node packed inside CompiledPlanImage.
 * Decouples Event count/topology from Pipeline count. */
struct EventSpec {
	uint32_t                       event_id;
	int32_t                        pipeline_id;
	MetaPipelineId                 meta_pipeline_id;
	StageId                        target_stage_id;
	OperatorId                     operator_id;
	uint32_t                       initial_deps;
	EventAction                    action;
	EventStageRole                 stage_role;
	uint16_t                       stage_op_idx;
	yaap::core::RelSlice<uint32_t> successors;
};

static_assert(std::is_trivially_copyable_v<EventSpec>);
static_assert(std::is_standard_layout_v<EventSpec>);

}  // namespace pg_yaap::pipeline
