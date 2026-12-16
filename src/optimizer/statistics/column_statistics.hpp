#pragma once

#include "optimizer/logical_operator.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace yaap {

struct DistinctCount {
	size_t distinct_count = 0;
	bool from_hll = false;
};

struct ColumnBindingKey {
	size_t table_index = 0;
	size_t column_index = 0;

	bool operator<(const ColumnBindingKey &other) const noexcept
	{
		if (table_index != other.table_index)
			return table_index < other.table_index;
		return column_index < other.column_index;
	}

	bool operator==(const ColumnBindingKey &other) const noexcept
	{
		return table_index == other.table_index && column_index == other.column_index;
	}

	bool operator!=(const ColumnBindingKey &other) const noexcept
	{
		return !(*this == other);
	}
};

struct ColumnStats {
	ColumnBinding binding{};
	DistinctCount distinct{};
	size_t base_distinct_count = 0;
	size_t filtered_distinct_count = 0;
	size_t base_cardinality = 0;
	size_t base_table_index = SIZE_MAX;
	double null_fraction = 0.0;
	bool has_stats = false;
	bool has_catalog_stats = false;
	bool has_scalar_bounds = false;
	double scalar_min = 0.0;
	double scalar_max = 0.0;
	std::string table_name;
	std::string column_name;
	std::shared_ptr<const void> host_column_stats;
};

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

ColumnBindingKey MakeColumnBindingKey(ColumnBinding binding) noexcept;
ColumnBindingKey FindEquivRep(const std::map<ColumnBindingKey, ColumnBindingKey> &parent,
							  ColumnBindingKey key);
bool UnionEquiv(std::map<ColumnBindingKey, ColumnBindingKey> &parent,
				ColumnBindingKey a,
				ColumnBindingKey b);

}  // namespace yaap
