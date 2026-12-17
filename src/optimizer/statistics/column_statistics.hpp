#pragma once

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/stats_provider.hpp"

#include <cstddef>
#include <vector>

namespace yaap {

struct UniqueKeyInfo {
	std::vector<ColumnBindingKey> columns;
	size_t domain_cardinality = 0;
};

struct AggregateOutputStats {
	bool has_stats = false;
	bool is_count_like = false;
	bool is_count_star = false;
	bool is_count_distinct = false;
	size_t input_cardinality = 0;
	size_t effective_input_cardinality = 0;
	size_t group_cardinality = 0;
};

}  // namespace yaap
