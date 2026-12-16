#pragma once

#include "optimizer/logical_operator.hpp"

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace yaap {

/*
 * Canonical structural signature for a logical subplan modulo local TableIndex
 * numbering, used by CommonSubplanElimination's analysis phase.
 */
struct SubtreeSignature {
	bool eligible = false;
	bool has_join_or_agg = false;
	bool has_agg = false;
	size_t sum_base_scan_rows = 0;
	std::string key;
	std::map<size_t, size_t> table_to_canon;
	std::vector<size_t> canon_to_table;
	std::map<size_t, LogicalGet *> canon_to_get;
};

void ComputeSubtreeSignatures(LogicalOperator *op,
							  std::map<LogicalOperator *, SubtreeSignature> &sigs);

}  // namespace yaap
