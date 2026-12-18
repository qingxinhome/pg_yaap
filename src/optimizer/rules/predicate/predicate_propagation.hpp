#pragma once

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_rule.hpp"

#include <cstddef>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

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
