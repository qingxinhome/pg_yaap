#pragma once

#include "optimizer/access_path_provider.hpp"
#include "optimizer/stats_provider.hpp"

#include <cstddef>
#include <cstdint>

namespace yaap::postgres {

class PgStatsProvider final : public yaap::StatsProvider, public yaap::AccessPathProvider {
public:
	static const PgStatsProvider &Instance() noexcept;

	static size_t EstimateBaseRelationCardinality(
		uint32_t relid,
		size_t fallback = 0);

	static size_t EstimatePartitionLeafCardinality(uint32_t relid);

	bool PopulateGetStats(const yaap::LogicalGet &get, yaap::RelationStats &out_stats) const override;

	double EstimateComparisonSelectivity(
		const yaap::ColumnStats &column,
		const yaap::BoundConstantExpression *constant,
		const std::string &op_name) const override;

	double EstimateCombinedSelectivity(
		const yaap::ColumnStats &column,
		const std::vector<yaap::ColumnFilterConstraint> &constraints) const override;

	bool SelectTableAccessPath(
		const yaap::TableAccessPathRequest &request,
		yaap::TableAccessPath &out_path) const override;
};

}  // namespace yaap::postgres
