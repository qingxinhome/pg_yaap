#pragma once

#include "optimizer/logical_operator.hpp"

#include <memory>
#include <string>
#include <vector>

namespace yaap {

struct ColumnStats;
struct RelationStats;

struct ColumnFilterConstraint {
	BoundConstantExpression *constant = nullptr;
	std::string op_name;
	Expression *expression = nullptr;
};

/*
 * Pure catalog statistics & predicate selectivity interface for logical
 * optimization (Layer 2). Orthogonal to physical AccessPathProvider (Layer 4);
 * host adapters such as PgStatsProvider implement both interfaces separately.
 */
class StatsProvider {
public:
	virtual ~StatsProvider() = default;

	virtual bool PopulateGetStats(const LogicalGet &get, RelationStats &out_stats) const = 0;

	virtual double EstimateComparisonSelectivity(
		const ColumnStats &column,
		const BoundConstantExpression *constant,
		const std::string &op_name) const = 0;

	virtual double EstimateCombinedSelectivity(
		const ColumnStats &column,
		const std::vector<ColumnFilterConstraint> &constraints) const = 0;
};

}  // namespace yaap
