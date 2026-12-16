#pragma once

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/optimizer_rule.hpp"
#include "optimizer/statistics/column_statistics.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

/*
 * Shared cross-side constant-equality inference helpers (also invoked during
 * FilterPushdown across JOIN_INNER / JOIN_LEFT / JOIN_SEMI / JOIN_ANTI / CROSS_PRODUCT).
 */
void CollectKnownOutputConstants(
	const LogicalOperator *op,
	std::map<BindingKey, const BoundConstantExpression *> &out);

std::unique_ptr<Expression> TryDeriveRightFilterFromLeftConstant(
	const BoundFunctionExpression *fn,
	const std::map<BindingKey, const BoundConstantExpression *> &left_const_eqs,
	const std::set<size_t> &right_tables,
	const std::map<BindingKey, const BoundConstantExpression *> *right_const_eqs = nullptr);

class PredicatePropagation : public OptimizerRule {
public:
	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	struct EqualityClass {
		std::set<ColumnBindingKey> columns;
		bool has_constant = false;
		std::unique_ptr<BoundConstantExpression> constant;
		std::map<ColumnBindingKey, std::pair<std::string, std::string>> labels;
		std::map<ColumnBindingKey, core::LogicalType> column_types;
	};

	std::unique_ptr<LogicalOperator> Rewrite(std::unique_ptr<LogicalOperator> plan);
	void CollectEqualities(LogicalOperator *op, std::vector<Expression *> &equalities);
	void CollectConjuncts(Expression *expression, std::vector<Expression *> &conjuncts) const;
	bool IsEqualityPredicate(Expression *expression) const;
	bool IsColumnConstantEquality(Expression *expression,
								  ColumnBinding &binding,
								  BoundConstantExpression *&constant) const;
	bool IsColumnColumnEquality(Expression *expression,
								ColumnBinding &left,
								ColumnBinding &right) const;
	std::unique_ptr<LogicalOperator> InjectFilters(
		std::unique_ptr<LogicalOperator> plan,
		std::map<size_t, std::vector<std::unique_ptr<Expression>>> &filters);
	std::map<ColumnBindingKey, EqualityClass> BuildEqualityClasses(
		const std::vector<Expression *> &equalities) const;
	std::map<size_t, std::vector<std::unique_ptr<Expression>>> BuildDisjunctiveConstantFilters(
		LogicalOperator *op) const;
	std::map<size_t, std::vector<std::unique_ptr<Expression>>> BuildPropagatedFilters(
		const std::map<ColumnBindingKey, EqualityClass> &classes,
		const std::set<ColumnBindingKey> &direct_constant_bindings) const;
	std::vector<std::unique_ptr<Expression>> BuildPropagatedEqualities(
		const std::map<ColumnBindingKey, EqualityClass> &classes,
		const std::set<std::string> &direct_column_equalities) const;
};

}  // namespace yaap
