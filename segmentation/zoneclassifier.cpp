#include "zoneclassifier.h"
#include <cctype>
#include <functional>

ZoneClassifier::ZoneClassifier(const std::string &yaml_file)
{
    loadRules(yaml_file);
}

ZoneType ZoneClassifier::classify(const ZoneFeatures &z)
{
    /* 1. заполняем числовые признаки */
    *A_      = z.A;
    *P_      = z.P;
    *C_      = z.C;
    *AR_     = z.AR;
    *N_      = static_cast<double>(z.N);
    *w_avg_  = z.w_avg;
    *w_min_  = z.w_min;

    *L_=z.L; *W_=z.W; *D_=z.D; *S_=z.S; *T_=z.T; *B_=z.B;
    std::fill(evaluated_.begin(),evaluated_.end(),0);
    for (size_t i=0;i<rules_.size();++i)
        if(evaluate(i))return ZoneType{rules_[i].type};
    return ZoneType{registry_->unknown()};
}

bool ZoneClassifier::evaluate(size_t i)
{
    auto& rule=rules_[i];
    if(evaluated_[i])return *rule.result!=0.;
    for(size_t d:rule.dependencies)evaluate(d);
    *rule.result=rule.expr.value()!=0.?1.:0.;
    evaluated_[i]=1;
    return *rule.result!=0.;
}

void ZoneClassifier::loadRules(const std::string &path)
{
    YAML::Node root = YAML::LoadFile(path);

    /* 0. построить реестр типов */
    registry_ = std::make_unique<TypeRegistry>();
    if (!root["types"] || !registry_->load(root["types"]))
        throw std::runtime_error("ZoneClassifier: section 'types' missing or invalid");

    const YAML::Node yaml_rules = root["rules"];
    if (!yaml_rules)
        throw std::runtime_error("ZoneClassifier: section 'rules' missing");

    // Common symbol table for ExprTk(shared among all rules)
    syms_.add_constants();

    // ❶ Feature variables
    A_     = addVar("A");
    P_     = addVar("P");
    C_     = addVar("C");
    AR_    = addVar("AR");
    N_     = addVar("N");
    w_avg_ = addVar("w_avg");
    w_min_ = addVar("w_min");
    L_=addVar("L"); W_=addVar("W"); D_=addVar("D");
    S_=addVar("S"); T_=addVar("T"); B_=addVar("B");

    // ❷ For rule dependency tracking we create one double per rule name
    for (const auto& y : yaml_rules)
    {
        const std::string name = y["name"].as<std::string>();
        rule_results_[name] = addVar(name);   // default 0
    }

    // ❸ Parse every rule, compile expression
    for (const auto& y : yaml_rules)
    {
        Rule r;
        r.name     = y["name"].as<std::string>();
        r.result=rule_results_.at(r.name);
        r.priority = y["priority"] ? y["priority"].as<int>() : 0;

        /* путь типа, например "Passage.Corridor" */
        std::string type_path = y["type"].as<std::string>();
        r.type = registry_->get(type_path);
        if (!r.type)
            throw std::runtime_error("Unknown type path '" + type_path +
                                     "' used in rule '" + r.name + "'");

        /* компиляция выражения */
        r.expr.register_symbol_table(syms_);
        const std::string expr_str = y["expr"].as<std::string>();
        parser_.dec().collect_variables()=true;
        if (!parser_.compile(expr_str, r.expr))
            throw std::runtime_error("ExprTk error in rule '" + r.name +
                                     "': " + parser_.error());

        std::vector<exprtk::parser<double>::dependent_entity_collector::symbol_t> symbols;
        parser_.dec().symbols(symbols);
        for(const auto& symbol:symbols)r.vars.push_back(symbol.first);
        rules_.push_back(std::move(r));
    }

    // ❹ Sort by priority ↓
    std::stable_sort(rules_.begin(), rules_.end(),
              [](const Rule& a, const Rule& b){ return a.priority > b.priority; });
    const auto lower=[](std::string name){
        for(char& c:name)c=char(std::tolower(static_cast<unsigned char>(c)));
        return name;
    };
    std::unordered_map<std::string,size_t> index;
    for(size_t i=0;i<rules_.size();++i)
        if(!index.emplace(lower(rules_[i].name),i).second)
            throw std::runtime_error("Duplicate rule name: "+rules_[i].name);
    for(auto& rule:rules_)for(const auto& var:rule.vars) {
        auto it=index.find(lower(var));
        if(it!=index.end())rule.dependencies.push_back(it->second);
    }
    // Reject cycles during configuration, not in the per-zone evaluator.
    std::vector<unsigned char> state(rules_.size(),0);
    std::function<void(size_t)> visit=[&](size_t i){
        if(state[i]==2)return;
        if(state[i]==1)throw std::runtime_error("Cyclic rule dependency: "+rules_[i].name);
        state[i]=1;
        for(auto d:rules_[i].dependencies)visit(d);
        state[i]=2;
    };
    for(size_t i=0;i<rules_.size();++i)visit(i);
    evaluated_.resize(rules_.size());
}

double *ZoneClassifier::addVar(const std::string &name)
{
    if(!syms_.add_variable(name, var_pool_[name]))
        throw std::runtime_error("Duplicate or reserved classifier symbol: "+name);
    return &var_pool_[name];
}
