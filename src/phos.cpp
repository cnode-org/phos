#include "ocl/phos/phos.hpp"

#include "ocl/resource/resource_frame.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <sstream>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "ocl/digest/digest.hpp"

namespace ocl::phos {
namespace {

constexpr std::uint32_t kPrismMetalDefaultMaxThreadgroupLocalMemoryBytes = 32768;
constexpr std::uint32_t kPrismMetalDefaultThreadgroupWidth = 16;
constexpr std::uint32_t kPrismMetalDefaultThreadgroupHeight = 16;
constexpr std::uint32_t kPrismMetalFloat4Bytes = 16;

struct PrismMetalThreadgroupPlan {
  std::uint32_t width = kPrismMetalDefaultThreadgroupWidth;
  std::uint32_t height = kPrismMetalDefaultThreadgroupHeight;
  std::uint32_t localMemoryBytes = 0;
  bool usesLocalCache = false;
};

enum class TokenKind {
  identifier,
  number,
  symbol,
  arrow,
  range,
  end
};

struct Token {
  TokenKind kind = TokenKind::end;
  std::string text;
  std::size_t offset = 0;
};

struct Type {
  std::string spelling;

  [[nodiscard]] bool valid() const {
    return !spelling.empty() && spelling != "<invalid>";
  }

  [[nodiscard]] bool scalar() const {
    return spelling == "number";
  }

  [[nodiscard]] bool boolean() const {
    return spelling == "bool";
  }

  [[nodiscard]] bool rgb() const {
    return spelling == "rgb";
  }

  [[nodiscard]] bool xyz() const {
    return spelling == "xyz";
  }

  [[nodiscard]] bool vec3() const {
    return spelling == "vec3";
  }

  [[nodiscard]] bool rank3() const {
    return spelling == "rank3";
  }

  [[nodiscard]] bool mask3() const {
    return spelling == "mask3";
  }

  [[nodiscard]] bool vector3() const {
    return rgb() || xyz() || vec3() || rank3() || mask3();
  }
};

const Type kInvalidType{ "<invalid>" };
const Type kNumber{ "number" };
const Type kBool{ "bool" };
const Type kRgb{ "rgb" };
const Type kXyz{ "xyz" };
const Type kVec3{ "vec3" };
const Type kMask3{ "mask3" };
const Type kRank3{ "rank3" };

struct Expr {
  Type type;
  std::string canonical;
  std::size_t node = 0;
  std::size_t sourceByteStart = 0;
  std::size_t sourceByteEnd = 0;
};

struct FunctionSig {
  std::vector<FunctionParam> parameters;
  Type returnType;
};

struct StructInfo {
  std::unordered_map<std::string, Type> fields;
};

struct GlobalInfo {
  Type type;
  DependencyKind dependencyKind = DependencyKind::constant;
};

[[nodiscard]] bool sameType(const Type& lhs, const Type& rhs) {
  return lhs.spelling == rhs.spelling;
}

[[nodiscard]] bool scalarOrVector(const Type& type) {
  return type.scalar() || type.rgb() || type.xyz() || type.vec3();
}

[[nodiscard]] bool canAssign(const Type& expected, const Type& actual) {
  return expected.valid() && actual.valid() && sameType(expected, actual);
}

[[nodiscard]] std::string digestIdentity(std::string_view prefix, std::string_view bytes) {
  const auto* data = reinterpret_cast<const std::uint8_t*>(bytes.data());
  return digest::blake3PrefixedBase58b12(
    std::string(prefix),
    std::span<const std::uint8_t>(data, bytes.size())
  );
}

[[nodiscard]] std::string normalizeNumber(std::string text) {
  if(text.find('.') == std::string::npos) {
    return text;
  }
  while(text.size() > 1 && text.back() == '0') {
    text.pop_back();
  }
  if(!text.empty() && text.back() == '.') {
    text.pop_back();
  }
  return text.empty() ? "0" : text;
}

class Lexer {
public:
  explicit Lexer(std::string_view source) : source_(source) {}

  [[nodiscard]] std::vector<Token> lex(std::vector<Diagnostic>& diagnostics) {
    std::vector<Token> tokens;
    while(position_ < source_.size()) {
      const char c = source_[position_];
      if(std::isspace(static_cast<unsigned char>(c))) {
        ++position_;
        continue;
      }
      if(c == '/' && peek(1) == '/') {
        position_ += 2;
        while(position_ < source_.size() && source_[position_] != '\n') {
          ++position_;
        }
        continue;
      }
      if(std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
        tokens.push_back(lexIdentifier());
        continue;
      }
      if(std::isdigit(static_cast<unsigned char>(c)) ||
        (c == '.' && std::isdigit(static_cast<unsigned char>(peek(1))))) {
        tokens.push_back(lexNumber());
        continue;
      }
      if(c == '-' && peek(1) == '>') {
        tokens.push_back({ TokenKind::arrow, "->", position_ });
        position_ += 2;
        continue;
      }
      if(c == '.' && peek(1) == '.') {
        tokens.push_back({ TokenKind::range, "..", position_ });
        position_ += 2;
        continue;
      }
      if(isSymbol(c)) {
        if((c == '<' || c == '>' || c == '=' || c == '!') && peek(1) == '=') {
          tokens.push_back({ TokenKind::symbol, std::string{ c, '=' }, position_ });
          position_ += 2;
          continue;
        }
        tokens.push_back({ TokenKind::symbol, std::string(1, c), position_ });
        ++position_;
        continue;
      }
      diagnostics.push_back({ DiagnosticSeverity::error, "phos.lex.invalid-character",
        "invalid character in Phos source", position_ });
      ++position_;
    }
    tokens.push_back({ TokenKind::end, "", source_.size() });
    return tokens;
  }

private:
  [[nodiscard]] char peek(std::size_t ahead) const {
    const std::size_t offset = position_ + ahead;
    return offset < source_.size() ? source_[offset] : '\0';
  }

  [[nodiscard]] static bool isSymbol(char c) {
    constexpr std::string_view symbols = "{}[]():,@.+-*/<>=!";
    return symbols.find(c) != std::string_view::npos;
  }

  [[nodiscard]] Token lexIdentifier() {
    const std::size_t start = position_;
    while(position_ < source_.size()) {
      const char c = source_[position_];
      if(!std::isalnum(static_cast<unsigned char>(c)) && c != '_') {
        break;
      }
      ++position_;
    }
    return { TokenKind::identifier, std::string(source_.substr(start, position_ - start)), start };
  }

  [[nodiscard]] Token lexNumber() {
    const std::size_t start = position_;
    bool seenDot = false;
    while(position_ < source_.size()) {
      const char c = source_[position_];
      if(c == '.') {
        if(seenDot || peek(1) == '.') {
          break;
        }
        seenDot = true;
        ++position_;
        continue;
      }
      if(!std::isdigit(static_cast<unsigned char>(c))) {
        break;
      }
      ++position_;
    }
    return { TokenKind::number, normalizeNumber(std::string(source_.substr(start, position_ - start))), start };
  }

  std::string_view source_;
  std::size_t position_ = 0;
};

class Parser {
public:
  Parser(std::string_view sourceName, std::vector<Token> tokens, std::vector<Diagnostic> diagnostics)
    : sourceName_(sourceName), tokens_(std::move(tokens)), diagnostics_(std::move(diagnostics)) {}

  [[nodiscard]] CompileResult parse() {
    parseModuleHeader();
    while(!atEnd()) {
      if(matchIdentifier("requires")) {
        parseRequires();
      } else if(matchIdentifier("struct")) {
        parseStruct();
      } else if(matchIdentifier("const")) {
        parseConst();
      } else if(matchIdentifier("parameter")) {
        parseParameter();
      } else if(matchIdentifier("context")) {
        parseContext();
      } else if(matchIdentifier("canonical")) {
        if(!matchIdentifier("fn")) {
          diagnostic("phos.parse.canonical", "expected function declaration after canonical");
          continue;
        }
        parseFunction(true);
      } else if(matchIdentifier("fn")) {
        parseFunction(false);
      } else {
        unsupportedOrExpected("top-level declaration");
        advance();
      }
    }

    if(diagnostics_.empty()) {
      module_.identity = identityFor(module_.canonical);
    }
    module_.expressions = std::move(expressions_);
    return { module_, diagnostics_ };
  }

private:
  [[nodiscard]] bool atEnd() const {
    return peek().kind == TokenKind::end;
  }

  [[nodiscard]] const Token& peek(std::size_t ahead = 0) const {
    const std::size_t offset = std::min(position_ + ahead, tokens_.size() - 1);
    return tokens_[offset];
  }

  [[nodiscard]] const Token& previous() const {
    return tokens_[position_ - 1];
  }

  const Token& advance() {
    if(!atEnd()) {
      ++position_;
    }
    return previous();
  }

  [[nodiscard]] bool checkSymbol(std::string_view text) const {
    return peek().kind == TokenKind::symbol && peek().text == text;
  }

  bool matchSymbol(std::string_view text) {
    if(!checkSymbol(text)) {
      return false;
    }
    advance();
    return true;
  }

  bool matchRange() {
    if(peek().kind != TokenKind::range) {
      return false;
    }
    advance();
    return true;
  }

  bool matchArrow() {
    if(peek().kind != TokenKind::arrow) {
      return false;
    }
    advance();
    return true;
  }

  [[nodiscard]] bool checkIdentifier(std::string_view text) const {
    return peek().kind == TokenKind::identifier && peek().text == text;
  }

  bool matchIdentifier(std::string_view text) {
    if(!checkIdentifier(text)) {
      return false;
    }
    advance();
    return true;
  }

  [[nodiscard]] std::string expectIdentifier(std::string_view expected) {
    if(peek().kind == TokenKind::identifier) {
      return advance().text;
    }
    diagnostic("phos.parse.expected-identifier", "expected " + std::string(expected));
    return {};
  }

  [[nodiscard]] std::string expectQualifiedIdentifier(std::string_view expected) {
    std::string name = expectIdentifier(expected);
    while(matchSymbol(".")) {
      name += ".";
      name += expectIdentifier(expected);
    }
    return name;
  }

  [[nodiscard]] std::string expectNumber(std::string_view expected) {
    if(peek().kind == TokenKind::number) {
      return advance().text;
    }
    diagnostic("phos.parse.expected-number", "expected " + std::string(expected));
    return {};
  }

  void expectSymbol(std::string_view text) {
    if(!matchSymbol(text)) {
      diagnostic("phos.parse.expected-symbol", "expected '" + std::string(text) + "'");
    }
  }

  void parseModuleHeader() {
    if(!matchIdentifier("module")) {
      diagnostic("phos.parse.expected-module", "expected module declaration");
      return;
    }
    std::string name = expectIdentifier("module name");
    while(matchSymbol(".")) {
      name += ".";
      name += expectIdentifier("module name segment");
    }
    expectSymbol("@");
    const std::string versionText = expectNumber("module version");
    module_.name = name;
    module_.version = versionText.empty() ? 0 : static_cast<std::uint32_t>(std::stoul(versionText));
    module_.canonical += "module " + name + "@" + versionText + ";";
  }

  void parseRequires() {
    module_.canonical += parseRequirementBlock(module_.requirements);
  }

  [[nodiscard]] std::string parseRequirementBlock(std::vector<RequirementDecl>& requirements) {
    expectSymbol("{");
    std::string canonical = "requires{";
    while(!atEnd() && !checkSymbol("}")) {
      RequirementDecl requirement;
      requirement.name = expectQualifiedIdentifier("requirement name");
      expectSymbol(":");
      canonical += requirement.name + ":";
      if(matchSymbol("[")) {
        while(!atEnd() && !checkSymbol("]")) {
          const std::string value = expectIdentifier("requirement value");
          requirement.values.push_back(value);
          canonical += value;
          matchSymbol(",");
        }
        expectSymbol("]");
      } else {
        const std::string value = expectIdentifier("requirement value");
        requirement.values.push_back(value);
        canonical += value;
      }
      requirements.push_back(requirement);
      canonical += ";";
    }
    expectSymbol("}");
    canonical += "};";
    return canonical;
  }

  void parseStruct() {
    StructDecl decl;
    decl.name = expectIdentifier("struct name");
    expectSymbol("{");
    module_.canonical += "struct " + decl.name + "{";
    StructInfo info;
    while(!atEnd() && !checkSymbol("}")) {
      Field field;
      field.name = expectIdentifier("field name");
      expectSymbol(":");
      const Type type = parseType();
      field.type = { type.spelling };
      decl.fields.push_back(field);
      info.fields[field.name] = type;
      module_.canonical += field.name + ":" + type.spelling + ";";
    }
    expectSymbol("}");
    module_.canonical += "};";
    structs_[decl.name] = info;
    module_.structs.push_back(std::move(decl));
  }

  void parseConst() {
    ConstantDecl decl;
    decl.name = expectIdentifier("constant name");
    expectSymbol(":");
    Type type = parseType();
    expectSymbol("=");
    Expr value = parseExpression({});
    if(!canAssign(type, value.type)) {
      diagnostic("phos.type.const", "constant '" + decl.name + "' has incompatible initializer");
    }
    decl.type = { type.spelling };
    decl.canonicalExpression = value.canonical;
    decl.expression = value.node;
    addGlobal(decl.name, type, DependencyKind::constant);
    module_.constants.push_back(decl);
    module_.canonical += "const " + decl.name + ":" + type.spelling + "=" + value.canonical + ";";
  }

  void parseParameter() {
    ParameterDecl decl;
    decl.name = expectIdentifier("parameter name");
    expectSymbol(":");
    Type type = parseType();
    decl.type = { type.spelling };
    expectSymbol("{");
    while(!atEnd() && !checkSymbol("}")) {
      if(matchIdentifier("default")) {
        expectSymbol(":");
        Expr value = parseExpression({});
        if(!canAssign(type, value.type)) {
          diagnostic("phos.type.parameter-default", "parameter '" + decl.name + "' default has incompatible type");
        }
        decl.canonicalDefault = value.canonical;
        decl.defaultExpression = value.node;
      } else if(matchIdentifier("range")) {
        expectSymbol(":");
        Expr minValue = parseExpression({});
        if(!matchRange()) {
          diagnostic("phos.parse.parameter-range", "expected '..' in parameter range");
        }
        Expr maxValue = parseExpression({});
        if(!type.scalar() || !minValue.type.scalar() || !maxValue.type.scalar()) {
          diagnostic("phos.type.parameter-range", "parameter range bounds must be number scalars");
        }
        decl.canonicalMin = minValue.canonical;
        decl.canonicalMax = maxValue.canonical;
        decl.minExpression = minValue.node;
        decl.maxExpression = maxValue.node;
      } else {
        unsupportedOrExpected("parameter property");
        advance();
      }
    }
    expectSymbol("}");
    addGlobal(decl.name, type, DependencyKind::parameter);
    module_.parameters.push_back(decl);
    module_.canonical += "parameter " + decl.name + ":" + type.spelling +
      "{default:" + decl.canonicalDefault;
    if(decl.canonicalMin && decl.canonicalMax) {
      module_.canonical += ";range:" + *decl.canonicalMin + ".." + *decl.canonicalMax;
    }
    module_.canonical += "};";
  }

  void parseContext() {
    ContextDecl decl;
    decl.name = expectIdentifier("context name");
    expectSymbol(":");
    Type type = parseType();
    decl.type = { type.spelling };
    addGlobal(decl.name, type, DependencyKind::context);
    module_.contexts.push_back(decl);
    module_.canonical += "context " + decl.name + ":" + type.spelling + ";";
  }

  void parseFunction(bool canonical) {
    FunctionDecl decl;
    decl.canonical = canonical;
    decl.name = expectIdentifier("function name");
    currentFunction_ = decl.name;
    std::unordered_map<std::string, Type> scope = globalTypes();
    currentDependencies_.clear();
    currentDependencyNames_.clear();

    expectSymbol("(");
    if(!checkSymbol(")")) {
      do {
        FunctionParam param;
        param.name = expectIdentifier("function parameter");
        expectSymbol(":");
        Type type = parseType();
        param.type = { type.spelling };
        scope[param.name] = type;
        decl.parameters.push_back(param);
      } while(matchSymbol(","));
    }
    expectSymbol(")");
    if(!matchArrow()) {
      diagnostic("phos.parse.function-return", "expected function return type");
    }
    Type returnType = parseType();
    decl.returnType = { returnType.spelling };
    std::string requirementsCanonical;
    if(matchIdentifier("requires")) {
      requirementsCanonical = parseRequirementBlock(decl.requirements);
    }
    expectSymbol("{");

    std::string body = "{";
    bool returned = false;
    while(!atEnd() && !checkSymbol("}")) {
      if(matchIdentifier("let")) {
        const std::string localName = expectIdentifier("local binding");
        expectSymbol("=");
        Expr value = parseExpression(scope);
        scope[localName] = value.type;
        decl.locals.push_back(localName);
        decl.bindings.push_back({ localName, { value.type.spelling }, value.node });
        body += "let " + localName + "=" + value.canonical + ";";
      } else if(matchIdentifier("return")) {
        Expr value = parseExpression(scope);
        if(!canAssign(returnType, value.type)) {
          diagnostic("phos.type.return", "function '" + decl.name + "' returns " +
            value.type.spelling + " where " + returnType.spelling + " is required");
        }
        body += "return " + value.canonical + ";";
        decl.returnExpression = value.node;
        returned = true;
      } else {
        unsupportedOrExpected("function statement");
        advance();
      }
    }
    expectSymbol("}");
    body += "}";
    if(!returned) {
      diagnostic("phos.type.missing-return", "function '" + decl.name + "' does not return a value");
    }

    decl.canonicalBody = body;
    decl.dependencies = currentDependencies_;
    functions_[decl.name] = { decl.parameters, returnType };
    module_.functions.push_back(decl);
    module_.canonical += std::string(canonical ? "canonical fn " : "fn ") + decl.name + "(";
    for(std::size_t index = 0; index < decl.parameters.size(); ++index) {
      if(index > 0) {
        module_.canonical += ",";
      }
      module_.canonical += decl.parameters[index].name + ":" + decl.parameters[index].type.spelling;
    }
    module_.canonical += ")->" + returnType.spelling + requirementsCanonical + body + ";";
    currentFunction_.clear();
  }

  [[nodiscard]] Type parseType() {
    const std::string name = expectIdentifier("type");
    if(name == "number" || name == "bool" || name == "mask3" || name == "rank3") {
      return { name };
    }
    if(name == "f32" || name == "f64") {
      diagnostic("phos.type.explicit-precision",
        "explicit source precision is not supported by Phos v0; use semantic number");
      return kInvalidType;
    }
    if(name == "rgb" || name == "vec3" || name == "xyz" || name == "lab" || name == "cmyk") {
      if(matchSymbol("<")) {
        const std::string ignoredElement = expectIdentifier("type parameter");
        (void)ignoredElement;
        expectSymbol(">");
        diagnostic("phos.type.explicit-precision",
          "explicit source precision is not supported by Phos v0; use semantic " + name);
        return kInvalidType;
      }
      return { name };
    }
    if(structs_.contains(name)) {
      return { name };
    }
    diagnostic("phos.type.unknown", "unknown type '" + name + "'");
    return kInvalidType;
  }

  [[nodiscard]] Expr parseExpression(const std::unordered_map<std::string, Type>& scope, int minPrecedence = 0) {
    Expr lhs = parsePrefix(scope);
    while(true) {
      const std::string op = peek().text;
      const int precedence = binaryPrecedence(op);
      if(precedence < minPrecedence) {
        break;
      }
      advance();
      Expr rhs = parseExpression(scope, precedence + 1);
      lhs = binaryExpr(std::move(lhs), op, std::move(rhs));
    }
    return lhs;
  }

  [[nodiscard]] Expr parsePrefix(const std::unordered_map<std::string, Type>& scope) {
    if(checkIdentifier("if")) {
      advance();
      return parseIf(scope);
    }
    if(isUnsupportedKeyword(peek().text)) {
      diagnostic("phos.parse.unsupported", "unsupported Phos construct '" + peek().text + "'");
      advance();
      return makeExpr(ExpressionKind::literal, kInvalidType, "<invalid>", "<invalid>", {});
    }
    if(matchSymbol("-")) {
      const Token opToken = previous();
      Expr value = parsePrefix(scope);
      if(!value.type.scalar()) {
        diagnostic("phos.type.unary", "unary '-' expects number");
        return makeExpr(ExpressionKind::unary, kInvalidType, "(-" + value.canonical + ")", "-",
          { value.node }, opToken.offset, value.sourceByteEnd);
      }
      return makeExpr(ExpressionKind::unary, kNumber, "(-" + value.canonical + ")", "-",
        { value.node }, opToken.offset, value.sourceByteEnd);
    }
    if(matchSymbol("(")) {
      const Token openToken = previous();
      Expr value = parseExpression(scope);
      expectSymbol(")");
      value.canonical = "(" + value.canonical + ")";
      value.sourceByteStart = openToken.offset;
      value.sourceByteEnd = tokenEnd(previous());
      if(value.node < expressions_.size()) {
        expressions_[value.node].sourceByteStart = value.sourceByteStart;
        expressions_[value.node].sourceByteEnd = value.sourceByteEnd;
      }
      return value;
    }
    if(peek().kind == TokenKind::number) {
      const Token token = advance();
      return makeExpr(ExpressionKind::literal, kNumber, token.text, token.text, {},
        token.offset, tokenEnd(token));
    }
    if(peek().kind != TokenKind::identifier) {
      diagnostic("phos.parse.expression", "expected expression");
      advance();
      return makeExpr(ExpressionKind::literal, kInvalidType, "<invalid>", "<invalid>", {});
    }

    const Token nameToken = advance();
    const std::string name = nameToken.text;
    Expr expr;
    if(matchSymbol("(")) {
      std::vector<Expr> args;
      if(!checkSymbol(")")) {
        do {
          args.push_back(parseExpression(scope));
        } while(matchSymbol(","));
      }
      expectSymbol(")");
      expr = callExpr(name, args, nameToken.offset, tokenEnd(previous()));
    } else {
      const auto found = scope.find(name);
      if(found == scope.end()) {
        diagnostic("phos.type.undeclared", "undeclared value '" + name + "'");
        expr = makeExpr(ExpressionKind::value, kInvalidType, name, name, {},
          nameToken.offset, tokenEnd(nameToken));
      } else {
        expr = makeExpr(ExpressionKind::value, found->second, name, name, {},
          nameToken.offset, tokenEnd(nameToken));
        if(globals_.contains(name)) {
          addDependency(name);
        }
      }
    }

    while(matchSymbol(".")) {
      const std::string field = expectIdentifier("field name");
      expr = fieldExpr(std::move(expr), field, tokenEnd(previous()));
    }
    return expr;
  }

  [[nodiscard]] Expr parseIf(const std::unordered_map<std::string, Type>& scope) {
    const std::size_t start = previous().offset;
    Expr condition = parseExpression(scope);
    if(!condition.type.boolean()) {
      diagnostic("phos.type.if-condition", "if condition must be bool");
    }
    expectSymbol("{");
    Expr trueValue = parseBlockExpression(scope);
    expectSymbol("}");
    if(!matchIdentifier("else")) {
      diagnostic("phos.parse.if-else", "expected else branch");
      return makeExpr(ExpressionKind::conditional, kInvalidType,
        "if(" + condition.canonical + ")<invalid>", "if", { condition.node },
        start, condition.sourceByteEnd);
    }
    Expr falseValue;
    if(matchIdentifier("if")) {
      falseValue = parseIf(scope);
    } else {
      expectSymbol("{");
      falseValue = parseBlockExpression(scope);
      expectSymbol("}");
    }
    if(!sameType(trueValue.type, falseValue.type)) {
      diagnostic("phos.type.if-branches", "if branches must have the same type");
      return makeExpr(ExpressionKind::conditional, kInvalidType,
        "if(" + condition.canonical + "){" + trueValue.canonical + "}else{" + falseValue.canonical + "}",
        "if", { condition.node, trueValue.node, falseValue.node },
        start, falseValue.sourceByteEnd);
    }
    return makeExpr(ExpressionKind::conditional, trueValue.type,
      "if(" + condition.canonical + "){" + trueValue.canonical + "}else{" + falseValue.canonical + "}",
      "if", { condition.node, trueValue.node, falseValue.node },
      start, falseValue.sourceByteEnd);
  }

  [[nodiscard]] Expr parseBlockExpression(const std::unordered_map<std::string, Type>& scope) {
    if(matchIdentifier("return")) {
      return parseExpression(scope);
    }
    return parseExpression(scope);
  }

  [[nodiscard]] Expr fieldExpr(Expr base, const std::string& field, std::size_t fieldEnd) {
    if((base.type.rgb() || base.type.vec3()) && (field == "r" || field == "g" || field == "b")) {
      return makeExpr(ExpressionKind::field, kNumber, base.canonical + "." + field, field,
        { base.node }, base.sourceByteStart, fieldEnd);
    }
    if(base.type.xyz() && (field == "x" || field == "y" || field == "z")) {
      return makeExpr(ExpressionKind::field, kNumber, base.canonical + "." + field, field,
        { base.node }, base.sourceByteStart, fieldEnd);
    }
    if(const auto structFound = structs_.find(base.type.spelling); structFound != structs_.end()) {
      const auto fieldFound = structFound->second.fields.find(field);
      if(fieldFound != structFound->second.fields.end()) {
        return makeExpr(ExpressionKind::field, fieldFound->second, base.canonical + "." + field, field,
          { base.node }, base.sourceByteStart, fieldEnd);
      }
    }
    diagnostic("phos.type.field", "type '" + base.type.spelling + "' has no field '" + field + "'");
    return makeExpr(ExpressionKind::field, kInvalidType, base.canonical + "." + field, field,
      { base.node }, base.sourceByteStart, fieldEnd);
  }

  [[nodiscard]] Expr callExpr(
    const std::string& name,
    const std::vector<Expr>& args,
    std::size_t sourceByteStart,
    std::size_t sourceByteEnd
  ) {
    std::string canonical = name + "(";
    for(std::size_t index = 0; index < args.size(); ++index) {
      if(index > 0) {
        canonical += ",";
      }
      canonical += args[index].canonical;
    }
    canonical += ")";

    if(name == currentFunction_) {
      diagnostic("phos.type.recursion", "recursive function call '" + name + "' is not supported");
      return makeExpr(ExpressionKind::call, kInvalidType, canonical, name, childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    if(name == "rgb") {
      return constructorExpr(name, args, kRgb, canonical, sourceByteStart, sourceByteEnd);
    }
    if(name == "xyz") {
      return constructorExpr(name, args, kXyz, canonical, sourceByteStart, sourceByteEnd);
    }
    if(name == "vec3") {
      return constructorExpr(name, args, kVec3, canonical, sourceByteStart, sourceByteEnd);
    }
    if(name == "min" || name == "max") {
      return minMaxExpr(name, args, canonical, sourceByteStart, sourceByteEnd);
    }
    if(name == "clamp") {
      return clampExpr(args, canonical, sourceByteStart, sourceByteEnd);
    }
    if(name == "abs" || name == "sqrt" || name == "exp") {
      if(args.size() != 1 || !scalarOrVector(args[0].type)) {
        diagnostic("phos.type.call", name + " expects one scalar or vector argument");
        return makeExpr(ExpressionKind::call, kInvalidType, canonical, name, childNodes(args),
          sourceByteStart, sourceByteEnd);
      }
      return makeExpr(ExpressionKind::call, args[0].type, canonical, name, childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    if(name == "pow") {
      if(args.size() != 2 ||
        !scalarOrVector(args[0].type) ||
        !(args[1].type.scalar() || sameType(args[0].type, args[1].type))) {
        diagnostic("phos.type.call", "pow expects a scalar/vector base and scalar or matching exponent");
        return makeExpr(ExpressionKind::call, kInvalidType, canonical, name, childNodes(args),
          sourceByteStart, sourceByteEnd);
      }
      return makeExpr(ExpressionKind::call, args[0].type, canonical, name, childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    if(name == "smoothstep") {
      if(args.size() != 3 || !args[0].type.scalar() || !args[1].type.scalar() || !scalarOrVector(args[2].type)) {
        diagnostic("phos.type.call", "smoothstep expects number edges and scalar/vector input");
        return makeExpr(ExpressionKind::call, kInvalidType, canonical, name, childNodes(args),
          sourceByteStart, sourceByteEnd);
      }
      return makeExpr(ExpressionKind::call, args[2].type, canonical, name, childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    if(name == "dot") {
      if(args.size() != 2 ||
        !((args[0].type.rgb() && args[1].type.vec3()) ||
          (args[0].type.xyz() && args[1].type.vec3()) ||
          (args[0].type.vec3() && args[1].type.vec3()))) {
        diagnostic("phos.type.call", "dot expects color/vec3 compatible inputs");
        return makeExpr(ExpressionKind::call, kInvalidType, canonical, name, childNodes(args),
          sourceByteStart, sourceByteEnd);
      }
      return makeExpr(ExpressionKind::call, kNumber, canonical, name, childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    if(name == "length") {
      if(args.size() != 1 || !(args[0].type.rgb() || args[0].type.xyz() || args[0].type.vec3())) {
        diagnostic("phos.type.call", "length expects color or vec3");
        return makeExpr(ExpressionKind::call, kInvalidType, canonical, name, childNodes(args),
          sourceByteStart, sourceByteEnd);
      }
      return makeExpr(ExpressionKind::call, kNumber, canonical, name, childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    if(name == "component_rank") {
      if(args.size() != 1 || !args[0].type.rgb()) {
        diagnostic("phos.type.call", "component_rank expects rgb");
        return makeExpr(ExpressionKind::call, kInvalidType, canonical, name, childNodes(args),
          sourceByteStart, sourceByteEnd);
      }
      return makeExpr(ExpressionKind::call, kRank3, canonical, name, childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    if(name == "select") {
      return selectExpr(args, canonical, sourceByteStart, sourceByteEnd);
    }

    const auto found = functions_.find(name);
    if(found == functions_.end()) {
      diagnostic("phos.type.unknown-call", "unknown function '" + name + "'");
      return makeExpr(ExpressionKind::call, kInvalidType, canonical, name, childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    if(found->second.parameters.size() != args.size()) {
      diagnostic("phos.type.call-arity", "function '" + name + "' called with wrong number of arguments");
      return makeExpr(ExpressionKind::call, kInvalidType, canonical, name, childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    for(std::size_t index = 0; index < args.size(); ++index) {
      if(!canAssign({ found->second.parameters[index].type.spelling }, args[index].type)) {
        diagnostic("phos.type.call-argument", "function '" + name + "' argument type mismatch");
        return makeExpr(ExpressionKind::call, kInvalidType, canonical, name, childNodes(args),
          sourceByteStart, sourceByteEnd);
      }
    }
    return makeExpr(ExpressionKind::call, found->second.returnType, canonical, name, childNodes(args),
      sourceByteStart, sourceByteEnd);
  }

  [[nodiscard]] Expr constructorExpr(
    const std::string& name,
    const std::vector<Expr>& args,
    const Type& resultType,
    const std::string& canonical,
    std::size_t sourceByteStart,
    std::size_t sourceByteEnd
  ) {
    if(args.size() != 3 || !args[0].type.scalar() || !args[1].type.scalar() || !args[2].type.scalar()) {
      diagnostic("phos.type.constructor", name + " expects three number values");
      return makeExpr(ExpressionKind::call, kInvalidType, canonical, name, childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    return makeExpr(ExpressionKind::call, resultType, canonical, name, childNodes(args),
      sourceByteStart, sourceByteEnd);
  }

  [[nodiscard]] Expr minMaxExpr(
    const std::string& name,
    const std::vector<Expr>& args,
    const std::string& canonical,
    std::size_t sourceByteStart,
    std::size_t sourceByteEnd
  ) {
    if(args.size() == 1 && (args[0].type.rgb() || args[0].type.xyz() || args[0].type.vec3())) {
      return makeExpr(ExpressionKind::call, kNumber, canonical, name, childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    if(args.size() == 2 && scalarOrVector(args[0].type) && sameType(args[0].type, args[1].type)) {
      return makeExpr(ExpressionKind::call, args[0].type, canonical, name, childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    diagnostic("phos.type.call", name + " expects one vector or two like-typed scalar/vector values");
    return makeExpr(ExpressionKind::call, kInvalidType, canonical, name, childNodes(args),
      sourceByteStart, sourceByteEnd);
  }

  [[nodiscard]] Expr clampExpr(
    const std::vector<Expr>& args,
    const std::string& canonical,
    std::size_t sourceByteStart,
    std::size_t sourceByteEnd
  ) {
    if(args.size() != 3 || !scalarOrVector(args[0].type)) {
      diagnostic("phos.type.call", "clamp expects value, low, high");
      return makeExpr(ExpressionKind::call, kInvalidType, canonical, "clamp", childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    if(args[0].type.scalar()) {
      if(args[1].type.scalar() && args[2].type.scalar()) {
        return makeExpr(ExpressionKind::call, args[0].type, canonical, "clamp", childNodes(args),
          sourceByteStart, sourceByteEnd);
      }
    } else if(
      (args[1].type.scalar() || sameType(args[0].type, args[1].type)) &&
      (args[2].type.scalar() || sameType(args[0].type, args[2].type))) {
      return makeExpr(ExpressionKind::call, args[0].type, canonical, "clamp", childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    diagnostic("phos.type.call", "clamp bounds are incompatible with value type");
    return makeExpr(ExpressionKind::call, kInvalidType, canonical, "clamp", childNodes(args),
      sourceByteStart, sourceByteEnd);
  }

  [[nodiscard]] Expr selectExpr(
    const std::vector<Expr>& args,
    const std::string& canonical,
    std::size_t sourceByteStart,
    std::size_t sourceByteEnd
  ) {
    if(args.size() != 3) {
      diagnostic("phos.type.call", "select expects mask, true value, false value");
      return makeExpr(ExpressionKind::call, kInvalidType, canonical, "select", childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    if(!sameType(args[1].type, args[2].type)) {
      diagnostic("phos.type.call", "select values must have the same type");
      return makeExpr(ExpressionKind::call, kInvalidType, canonical, "select", childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    if(args[0].type.boolean() || args[0].type.mask3()) {
      return makeExpr(ExpressionKind::call, args[1].type, canonical, "select", childNodes(args),
        sourceByteStart, sourceByteEnd);
    }
    diagnostic("phos.type.call", "select mask must be bool or mask3");
    return makeExpr(ExpressionKind::call, kInvalidType, canonical, "select", childNodes(args),
      sourceByteStart, sourceByteEnd);
  }

  [[nodiscard]] Expr binaryExpr(Expr lhs, const std::string& op, Expr rhs) {
    const std::string canonical = "(" + lhs.canonical + op + rhs.canonical + ")";
    if(isComparison(op)) {
      if((lhs.type.scalar() && rhs.type.scalar()) ||
        (lhs.type.vector3() && rhs.type.vector3() && sameType(lhs.type, rhs.type)) ||
        (lhs.type.rank3() && rhs.type.vec3())) {
        return makeExpr(ExpressionKind::binary, lhs.type.scalar() ? kBool : kMask3,
          canonical, op, { lhs.node, rhs.node }, lhs.sourceByteStart, rhs.sourceByteEnd);
      }
      diagnostic("phos.type.comparison", "comparison operands are incompatible");
      return makeExpr(ExpressionKind::binary, kInvalidType, canonical, op,
        { lhs.node, rhs.node }, lhs.sourceByteStart, rhs.sourceByteEnd);
    }
    if(op == "+" || op == "-") {
      if(sameType(lhs.type, rhs.type) && scalarOrVector(lhs.type)) {
        return makeExpr(ExpressionKind::binary, lhs.type, canonical, op,
          { lhs.node, rhs.node }, lhs.sourceByteStart, rhs.sourceByteEnd);
      }
      diagnostic("phos.type.binary", "add/subtract operands must have the same scalar/vector type");
      return makeExpr(ExpressionKind::binary, kInvalidType, canonical, op,
        { lhs.node, rhs.node }, lhs.sourceByteStart, rhs.sourceByteEnd);
    }
    if(op == "*" || op == "/") {
      if(lhs.type.scalar() && rhs.type.scalar()) {
        return makeExpr(ExpressionKind::binary, kNumber, canonical, op,
          { lhs.node, rhs.node }, lhs.sourceByteStart, rhs.sourceByteEnd);
      }
      if((lhs.type.rgb() || lhs.type.xyz() || lhs.type.vec3()) && rhs.type.scalar()) {
        return makeExpr(ExpressionKind::binary, lhs.type, canonical, op,
          { lhs.node, rhs.node }, lhs.sourceByteStart, rhs.sourceByteEnd);
      }
      if(lhs.type.scalar() && (rhs.type.rgb() || rhs.type.xyz() || rhs.type.vec3())) {
        return makeExpr(ExpressionKind::binary, rhs.type, canonical, op,
          { lhs.node, rhs.node }, lhs.sourceByteStart, rhs.sourceByteEnd);
      }
      if(sameType(lhs.type, rhs.type) && (lhs.type.rgb() || lhs.type.xyz() || lhs.type.vec3())) {
        return makeExpr(ExpressionKind::binary, lhs.type, canonical, op,
          { lhs.node, rhs.node }, lhs.sourceByteStart, rhs.sourceByteEnd);
      }
      diagnostic("phos.type.binary", "multiply/divide operands are incompatible");
      return makeExpr(ExpressionKind::binary, kInvalidType, canonical, op,
        { lhs.node, rhs.node }, lhs.sourceByteStart, rhs.sourceByteEnd);
    }
    diagnostic("phos.parse.operator", "unsupported operator '" + op + "'");
    return makeExpr(ExpressionKind::binary, kInvalidType, canonical, op,
      { lhs.node, rhs.node }, lhs.sourceByteStart, rhs.sourceByteEnd);
  }

  [[nodiscard]] static std::vector<std::size_t> childNodes(const std::vector<Expr>& args) {
    std::vector<std::size_t> output;
    output.reserve(args.size());
    for(const Expr& arg : args) {
      output.push_back(arg.node);
    }
    return output;
  }

  [[nodiscard]] Expr makeExpr(
    ExpressionKind kind,
    const Type& type,
    std::string canonical,
    std::string name,
    std::vector<std::size_t> children,
    std::size_t sourceByteStart = 0,
    std::size_t sourceByteEnd = 0
  ) {
    if(sourceByteEnd == 0 && !children.empty()) {
      sourceByteStart = std::numeric_limits<std::size_t>::max();
      for(const std::size_t child : children) {
        sourceByteStart = std::min(sourceByteStart, expressions_[child].sourceByteStart);
        sourceByteEnd = std::max(sourceByteEnd, expressions_[child].sourceByteEnd);
      }
    }
    const std::size_t node = expressions_.size();
    expressions_.push_back({
      kind,
      { type.spelling },
      canonical,
      std::move(name),
      sourceByteStart,
      sourceByteEnd,
      std::move(children)
    });
    return { type, std::move(canonical), node, sourceByteStart, sourceByteEnd };
  }

  [[nodiscard]] static std::size_t tokenEnd(const Token& token) {
    return token.offset + token.text.size();
  }

  [[nodiscard]] static int binaryPrecedence(const std::string& op) {
    if(isComparison(op)) {
      return 5;
    }
    if(op == "+" || op == "-") {
      return 10;
    }
    if(op == "*" || op == "/") {
      return 20;
    }
    return -1;
  }

  [[nodiscard]] static bool isComparison(const std::string& op) {
    return op == "<" || op == ">" || op == "<=" || op == ">=" || op == "==" || op == "!=";
  }

  [[nodiscard]] static bool isUnsupportedKeyword(const std::string& text) {
    static const std::unordered_set<std::string> unsupported{
      "for", "while", "loop", "import", "mut", "var", "extern"
    };
    return unsupported.contains(text);
  }

  void unsupportedOrExpected(std::string_view expected) {
    if(isUnsupportedKeyword(peek().text)) {
      diagnostic("phos.parse.unsupported", "unsupported Phos construct '" + peek().text + "'");
      return;
    }
    diagnostic("phos.parse.expected", "expected " + std::string(expected));
  }

  void diagnostic(std::string code, std::string message) {
    diagnostics_.push_back({ DiagnosticSeverity::error, std::move(code),
      sourceName_.empty() ? std::move(message) : std::string(sourceName_) + ": " + message,
      peek().offset });
  }

  [[nodiscard]] std::unordered_map<std::string, Type> globalTypes() const {
    std::unordered_map<std::string, Type> output;
    output.reserve(globals_.size());
    for(const auto& [name, info] : globals_) {
      output[name] = info.type;
    }
    return output;
  }

  void addGlobal(std::string name, Type type, DependencyKind kind) {
    globals_[std::move(name)] = { std::move(type), kind };
  }

  void addDependency(const std::string& name) {
    if(currentDependencyNames_.contains(name)) {
      return;
    }
    const auto found = globals_.find(name);
    if(found == globals_.end()) {
      return;
    }
    currentDependencyNames_.insert(name);
    currentDependencies_.push_back({ found->second.dependencyKind, name, { found->second.type.spelling } });
  }

  [[nodiscard]] static std::string identityFor(const std::string& canonical) {
    return digestIdentity("phm", canonical);
  }

  std::string_view sourceName_;
  std::vector<Token> tokens_;
  std::vector<Diagnostic> diagnostics_;
  std::size_t position_ = 0;
  Module module_;
  std::unordered_map<std::string, StructInfo> structs_;
  std::unordered_map<std::string, GlobalInfo> globals_;
  std::unordered_map<std::string, FunctionSig> functions_;
  std::vector<Expression> expressions_;
  std::vector<Dependency> currentDependencies_;
  std::unordered_set<std::string> currentDependencyNames_;
  std::string currentFunction_;
};

class PrismParser {
public:
  PrismParser(std::string_view sourceName, std::vector<Token> tokens, std::vector<Diagnostic> diagnostics)
    : sourceName_(sourceName), tokens_(std::move(tokens)), diagnostics_(std::move(diagnostics)) {}

  [[nodiscard]] PrismCompileResult parse() {
    parseModuleHeader();
    parseInstrumentHeader();
    while(!atEnd()) {
      if(matchIdentifier("const")) {
        parseConst();
      } else if(matchIdentifier("parameter")) {
        parseParameter();
      } else if(matchIdentifier("port")) {
        parsePort();
      } else if(matchIdentifier("temporary")) {
        parseTemporary();
      } else if(matchIdentifier("pass")) {
        parsePass();
      } else if(matchIdentifier("stencil")) {
        if(!matchIdentifier("fn")) {
          diagnostic("phos.prism.parse.stencil", "expected function declaration after stencil");
        } else {
          parseStencilFunction();
        }
      } else if(matchIdentifier("fn")) {
        parseHelperFunction();
      } else if(matchIdentifier("entry")) {
        parseEntry();
      } else {
        diagnostic("phos.prism.parse.expected", "expected PRISM instrument declaration");
        advance();
      }
    }
    validateReferences();
    if(diagnostics_.empty()) {
      module_.identity = digestIdentity("ppm", module_.canonical);
    }
    return { module_, diagnostics_ };
  }

private:
  [[nodiscard]] bool atEnd() const {
    return peek().kind == TokenKind::end;
  }

  [[nodiscard]] const Token& peek(std::size_t ahead = 0) const {
    const std::size_t offset = std::min(position_ + ahead, tokens_.size() - 1);
    return tokens_[offset];
  }

  const Token& advance() {
    if(!atEnd()) {
      ++position_;
    }
    return tokens_[position_ - 1];
  }

  [[nodiscard]] bool checkSymbol(std::string_view text) const {
    return peek().kind == TokenKind::symbol && peek().text == text;
  }

  bool matchSymbol(std::string_view text) {
    if(!checkSymbol(text)) {
      return false;
    }
    advance();
    return true;
  }

  bool matchRange() {
    if(peek().kind != TokenKind::range) {
      return false;
    }
    advance();
    return true;
  }

  bool matchArrow() {
    if(peek().kind != TokenKind::arrow) {
      return false;
    }
    advance();
    return true;
  }

  [[nodiscard]] bool checkIdentifier(std::string_view text) const {
    return peek().kind == TokenKind::identifier && peek().text == text;
  }

  bool matchIdentifier(std::string_view text) {
    if(!checkIdentifier(text)) {
      return false;
    }
    advance();
    return true;
  }

  [[nodiscard]] std::string expectIdentifier(std::string_view expected) {
    if(peek().kind == TokenKind::identifier) {
      return advance().text;
    }
    diagnostic("phos.prism.parse.expected-identifier", "expected " + std::string(expected));
    return {};
  }

  [[nodiscard]] std::string expectNumber(std::string_view expected) {
    if(peek().kind == TokenKind::number) {
      return advance().text;
    }
    diagnostic("phos.prism.parse.expected-number", "expected " + std::string(expected));
    return {};
  }

  [[nodiscard]] std::string expectIdentifierOrNumber(std::string_view expected) {
    if(peek().kind == TokenKind::identifier || peek().kind == TokenKind::number) {
      return advance().text;
    }
    diagnostic("phos.prism.parse.expected-value", "expected " + std::string(expected));
    return {};
  }

  void expectSymbol(std::string_view text) {
    if(!matchSymbol(text)) {
      diagnostic("phos.prism.parse.expected-symbol", "expected '" + std::string(text) + "'");
    }
  }

  void parseModuleHeader() {
    if(!matchIdentifier("module")) {
      diagnostic("phos.prism.parse.expected-module", "expected module declaration");
      return;
    }
    std::string name = expectIdentifier("module name");
    while(matchSymbol(".")) {
      name += ".";
      name += expectIdentifier("module name segment");
    }
    expectSymbol("@");
    const std::string versionText = expectNumber("module version");
    module_.name = name;
    module_.version = versionText.empty() ? 0 : static_cast<std::uint32_t>(std::stoul(versionText));
    module_.canonical += "module " + name + "@" + versionText + ";";
  }

  void parseInstrumentHeader() {
    if(!matchIdentifier("instrument")) {
      diagnostic("phos.prism.parse.expected-instrument", "expected instrument declaration");
      return;
    }
    module_.instrumentName = expectIdentifier("instrument name");
    module_.canonical += "instrument " + module_.instrumentName + ";";
  }

  void parseConst() {
    PrismConstantDecl decl;
    decl.name = expectIdentifier("constant name");
    expectSymbol(":");
    decl.type = { parseTypeSpelling() };
    expectSymbol("=");
    decl.canonicalValue = parseSignedAtom();
    module_.constants.push_back(decl);
    module_.canonical += "const " + decl.name + ":" + decl.type.spelling + "=" + decl.canonicalValue + ";";
    constantNames_.insert(decl.name);
  }

  void parseParameter() {
    ParameterDecl decl;
    decl.name = expectIdentifier("parameter name");
    expectSymbol(":");
    decl.type = { parseTypeSpelling() };
    expectSymbol("{");
    while(!atEnd() && !checkSymbol("}")) {
      if(matchIdentifier("default")) {
        expectSymbol(":");
        decl.canonicalDefault = parseSignedAtom();
      } else if(matchIdentifier("range")) {
        expectSymbol(":");
        decl.canonicalMin = parseSignedAtom();
        if(!matchRange()) {
          diagnostic("phos.prism.parse.parameter-range", "expected '..' in parameter range");
        }
        decl.canonicalMax = parseSignedAtom();
      } else {
        diagnostic("phos.prism.parse.parameter-property", "expected parameter property");
        advance();
      }
    }
    expectSymbol("}");
    module_.parameters.push_back(decl);
    module_.canonical += "parameter " + decl.name + ":" + decl.type.spelling +
      "{default:" + decl.canonicalDefault;
    if(decl.canonicalMin && decl.canonicalMax) {
      module_.canonical += ";range:" + *decl.canonicalMin + ".." + *decl.canonicalMax;
    }
    module_.canonical += "};";
    parameterNames_.insert(decl.name);
  }

  void parsePort() {
    PrismPortDecl decl;
    decl.name = expectIdentifier("port name");
    expectSymbol(":");
    decl.type = { parseTypeSpelling() };
    expectSymbol("{");
    while(!atEnd() && !checkSymbol("}")) {
      if(matchIdentifier("transfer")) {
        expectSymbol(":");
        decl.transfer = expectIdentifier("transfer value");
      } else if(matchIdentifier("range")) {
        expectSymbol(":");
        decl.range = expectIdentifier("range value");
      } else {
        diagnostic("phos.prism.parse.port-property", "expected port property");
        advance();
      }
    }
    expectSymbol("}");
    module_.ports.push_back(decl);
    module_.canonical += "port " + decl.name + ":" + decl.type.spelling +
      "{transfer:" + decl.transfer + ";range:" + decl.range + "};";
    portNames_.insert(decl.name);
  }

  void parseTemporary() {
    PrismTemporaryDecl decl;
    decl.name = expectIdentifier("temporary name");
    expectSymbol(":");
    decl.type = { parseTypeSpelling() };
    expectSymbol("{");
    while(!atEnd() && !checkSymbol("}")) {
      if(matchIdentifier("lifetime")) {
        expectSymbol(":");
        decl.lifetime = expectIdentifier("temporary lifetime");
      } else {
        diagnostic("phos.prism.parse.temporary-property", "expected temporary property");
        advance();
      }
    }
    expectSymbol("}");
    module_.temporaries.push_back(decl);
    module_.canonical += "temporary " + decl.name + ":" + decl.type.spelling +
      "{lifetime:" + decl.lifetime + "};";
    temporaryNames_.insert(decl.name);
  }

  void parsePass() {
    PrismPassDecl decl;
    decl.name = expectIdentifier("pass name");
    expectSymbol(":");
    decl.kind = expectIdentifier("pass kind");
    expectSymbol("{");
    while(!atEnd() && !checkSymbol("}")) {
      if(matchIdentifier("axis")) {
        expectSymbol(":");
        decl.axis = expectIdentifier("axis");
      } else if(matchIdentifier("input")) {
        expectSymbol(":");
        decl.input = expectIdentifier("input resource");
      } else if(matchIdentifier("output")) {
        expectSymbol(":");
        decl.output = expectIdentifier("output resource");
      } else if(matchIdentifier("stencil")) {
        expectSymbol(":");
        decl.stencilFunction = expectIdentifier("stencil function");
      } else if(matchIdentifier("radius")) {
        expectSymbol(":");
        decl.radius = expectIdentifierOrNumber("radius value");
      } else if(matchIdentifier("border")) {
        expectSymbol(":");
        decl.border = expectIdentifier("border value");
      } else if(matchIdentifier("read_extent")) {
        expectSymbol(":");
        decl.readExtent = parseValueUntilProperty();
      } else if(matchIdentifier("threadgroup")) {
        expectSymbol(":");
        decl.threadgroup = expectIdentifier("threadgroup strategy");
      } else if(matchIdentifier("local_cache")) {
        expectSymbol(":");
        decl.localCache = parseValueUntilProperty();
      } else {
        diagnostic("phos.prism.parse.pass-property", "expected pass property");
        advance();
      }
    }
    expectSymbol("}");
    module_.passes.push_back(decl);
    module_.canonical += "pass " + decl.name + ":" + decl.kind +
      "{axis:" + decl.axis +
      ";input:" + decl.input +
      ";output:" + decl.output +
      ";stencil:" + decl.stencilFunction +
      ";radius:" + decl.radius +
      ";border:" + decl.border +
      ";read_extent:" + decl.readExtent +
      ";threadgroup:" + decl.threadgroup +
      ";local_cache:" + decl.localCache +
      "};";
    passNames_.insert(decl.name);
  }

  void parseEntry() {
    PrismEntryDecl decl;
    decl.name = expectIdentifier("entry name");
    const auto body = parseFunctionBody();
    analyzeEntryBody(decl, body);
    module_.entries.push_back(decl);
    module_.canonical += "entry " + decl.name +
      "{stencil:" + decl.stencilFunction +
      ";input:" + decl.inputResource +
      ";axis:" + decl.axisSymbol +
      "};";
  }

  void parseStencilFunction() {
    PrismStencilDecl decl;
    decl.name = expectIdentifier("stencil function name");
    expectSymbol("(");
    auto source = parseFunctionParam();
    expectSymbol(",");
    auto coord = parseFunctionParam();
    expectSymbol(",");
    auto axis = parseFunctionParam();
    expectSymbol(")");
    if(!matchArrow()) {
      diagnostic("phos.prism.stencil.signature", "expected stencil return type");
    }
    decl.returnType = { parseTypeSpelling() };
    const auto body = parseFunctionBody();

    decl.sourceParameter = source.name;
    decl.sourceType = source.type;
    decl.coordParameter = coord.name;
    decl.coordType = coord.type;
    decl.axisParameter = axis.name;
    decl.axisType = axis.type;
    analyzeStencilBody(decl, body);

    if(!validateStencilSignature(decl)) {
      diagnostic("phos.prism.stencil.signature", "unsupported PRISM stencil signature for '" + decl.name + "'");
    }
    if(decl.radiusConstant.empty() || decl.offsetVariable.empty()) {
      diagnostic("phos.prism.stencil.sum", "PRISM stencil '" + decl.name + "' must use one bounded symmetric sum");
    }
    if(!decl.readsSource) {
      diagnostic("phos.prism.stencil.read", "PRISM stencil '" + decl.name + "' must read its source image");
    }
    if(!decl.normalizes) {
      diagnostic("phos.prism.stencil.normalizer", "PRISM stencil '" + decl.name + "' must normalize accumulated weights");
    }
    if(decl.weightFunction.empty()) {
      diagnostic("phos.prism.stencil.weight", "PRISM stencil '" + decl.name + "' must call a weight function");
    }

    if(!stencilFunctionNames_.insert(decl.name).second) {
      diagnostic("phos.prism.stencil.duplicate", "duplicate PRISM stencil '" + decl.name + "'");
    }
    module_.stencils.push_back(decl);
    stencilDecls_.emplace(decl.name, decl);
    module_.canonical += "stencil fn " + decl.name +
      "(" + decl.sourceParameter + ":" + decl.sourceType.spelling +
      "," + decl.coordParameter + ":" + decl.coordType.spelling +
      "," + decl.axisParameter + ":" + decl.axisType.spelling +
      ")->" + decl.returnType.spelling +
      "{offset:" + decl.offsetVariable +
      ";radius:" + decl.radiusConstant +
      ";weight:" + decl.weightFunction +
      ";weight_parameter:" + decl.weightParameter +
      ";reads_source:" + (decl.readsSource ? "true" : "false") +
      ";normalizes:" + (decl.normalizes ? "true" : "false") +
      "};";
  }

  void parseHelperFunction() {
    PrismHelperFunctionDecl decl;
    decl.name = expectIdentifier("helper function name");
    expectSymbol("(");
    auto offset = parseFunctionParam();
    std::optional<FunctionParam> sigma;
    if(matchSymbol(",")) {
      sigma = parseFunctionParam();
    }
    expectSymbol(")");
    if(!matchArrow()) {
      diagnostic("phos.prism.helper.signature", "expected helper return type");
    }
    decl.returnType = { parseTypeSpelling() };
    const auto body = parseFunctionBody();
    decl.offsetParameter = offset.name;
    decl.offsetType = offset.type;
    if(sigma) {
      decl.sigmaParameter = sigma->name;
      decl.sigmaType = sigma->type;
    }
    analyzeHelperFunction(decl, body);

    if(!validateGaussianWeightFunction(decl)) {
      diagnostic("phos.prism.helper.signature", "unsupported PRISM helper signature for '" + decl.name + "'");
    }
    if(decl.kind.empty()) {
      diagnostic("phos.prism.helper.body", "unsupported PRISM helper body for '" + decl.name + "'");
    }
    if(!helperFunctionNames_.insert(decl.name).second) {
      diagnostic("phos.prism.helper.duplicate", "duplicate PRISM helper function '" + decl.name + "'");
    }
    module_.helperFunctions.push_back(decl);
    helperDecls_.emplace(decl.name, decl);
    module_.canonical += "fn " + decl.name +
      "(" + decl.offsetParameter + ":" + decl.offsetType.spelling;
    if(!decl.sigmaParameter.empty()) {
      module_.canonical += "," + decl.sigmaParameter + ":" + decl.sigmaType.spelling;
    }
    module_.canonical += ")->" + decl.returnType.spelling +
      "{kind:" + decl.kind +
      ";epsilon:" + decl.epsilonConstant +
      "};";
  }

  [[nodiscard]] FunctionParam parseFunctionParam() {
    FunctionParam parameter;
    parameter.name = expectIdentifier("parameter name");
    expectSymbol(":");
    parameter.type = { parseTypeSpelling() };
    return parameter;
  }

  struct CapturedBlock {
    std::vector<Token> tokens;
    std::string canonical;
  };

  struct ParsedSum {
    std::string bindingName;
    std::string offsetVariable;
    std::string radiusConstant;
    std::size_t bodyStart = 0;
    std::size_t bodyEnd = 0;
  };

  [[nodiscard]] CapturedBlock parseFunctionBody() {
    expectSymbol("{");
    CapturedBlock body;
    int depth = 1;
    while(!atEnd() && depth > 0) {
      if(checkSymbol("{")) {
        const auto token = advance();
        ++depth;
        body.tokens.push_back(token);
        body.canonical += token.text;
      } else if(checkSymbol("}")) {
        const auto token = advance();
        --depth;
        if(depth > 0) {
          body.tokens.push_back(token);
          body.canonical += token.text;
        }
      } else {
        const auto token = advance();
        body.tokens.push_back(token);
        body.canonical += token.text;
      }
    }
    return body;
  }

  void analyzeStencilBody(PrismStencilDecl& decl, const CapturedBlock& body) {
    std::optional<ParsedSum> weighted;
    std::optional<ParsedSum> normalizer;
    std::size_t cursor = 0;
    while(cursor < body.tokens.size()) {
      const auto sum = parseLetSum(body.tokens, cursor);
      if(!sum) {
        ++cursor;
        continue;
      }
      if(!weighted) {
        weighted = sum;
      } else if(!normalizer) {
        normalizer = sum;
      }
      cursor = sum->bodyEnd + 1;
    }
    if(!weighted || !normalizer) {
      return;
    }
    if(weighted->offsetVariable != normalizer->offsetVariable ||
       weighted->radiusConstant != normalizer->radiusConstant) {
      return;
    }

    decl.offsetVariable = weighted->offsetVariable;
    decl.radiusConstant = weighted->radiusConstant;
    decl.readsSource = containsSourceRead(
      body.tokens,
      weighted->bodyStart,
      weighted->bodyEnd,
      decl.sourceParameter,
      decl.coordParameter,
      decl.axisParameter,
      decl.offsetVariable
    );
    const auto weightedCall = findHelperCall(
      body.tokens,
      weighted->bodyStart,
      weighted->bodyEnd,
      decl.offsetVariable
    );
    const auto normalizerCall = findHelperCall(
      body.tokens,
      normalizer->bodyStart,
      normalizer->bodyEnd,
      decl.offsetVariable
    );
    if(weightedCall && normalizerCall &&
       weightedCall->first == normalizerCall->first &&
       weightedCall->second == normalizerCall->second) {
      decl.weightFunction = weightedCall->first;
      decl.weightParameter = weightedCall->second;
    }
    decl.normalizes = containsReturnDivide(
      body.tokens,
      weighted->bindingName,
      normalizer->bindingName
    );
  }

  void analyzeHelperFunction(PrismHelperFunctionDecl& decl, const CapturedBlock& body) {
    const bool castsOffset = containsSequence(body.tokens, {
      "let", "x", "=", "f32", "(", decl.offsetParameter, ")"
    });
    const bool clampsSigma = containsSequence(body.tokens, {
      "let", "s", "=", "max", "(", decl.sigmaParameter, ","
    });
    const bool gaussianExpression =
      containsSequence(body.tokens, {
        "return", "exp", "(", "0", "-", "(", "x", "*", "x", ")", "/", "(", "2", "*", "s", "*", "s", ")", ")"
      }) ||
      containsSequence(body.tokens, {
        "return", "exp", "(", "-", "(", "x", "*", "x", ")", "/", "(", "2", "*", "s", "*", "s", ")", ")"
      });
    if(castsOffset && clampsSigma && gaussianExpression) {
      decl.kind = "gaussian_exp_squared";
      decl.epsilonConstant = findMaxSecondArgument(body.tokens, decl.sigmaParameter);
    } else if(containsSequence(body.tokens, { "return", "1" })) {
      decl.kind = "constant_one";
    }
  }

  void analyzeEntryBody(PrismEntryDecl& decl, const CapturedBlock& body) {
    for(std::size_t i = 0; i + 8 < body.tokens.size(); ++i) {
      if(tokenText(body.tokens, i, "return") &&
         body.tokens[i + 1].kind == TokenKind::identifier &&
         tokenText(body.tokens, i + 2, "(") &&
         body.tokens[i + 3].kind == TokenKind::identifier &&
         tokenText(body.tokens, i + 4, ",") &&
         tokenText(body.tokens, i + 5, "pixel") &&
         tokenText(body.tokens, i + 6, ",") &&
         body.tokens[i + 7].kind == TokenKind::identifier &&
         tokenText(body.tokens, i + 8, ")")) {
        decl.stencilFunction = body.tokens[i + 1].text;
        decl.inputResource = body.tokens[i + 3].text;
        decl.axisSymbol = body.tokens[i + 7].text;
        return;
      }
    }
    diagnostic("phos.prism.entry.body", "entry '" + decl.name + "' must return one stencil call");
  }

  [[nodiscard]] static bool tokenText(
    const std::vector<Token>& tokens,
    std::size_t index,
    std::string_view text
  ) {
    return index < tokens.size() && tokens[index].text == text;
  }

  [[nodiscard]] static std::optional<ParsedSum> parseLetSum(
    const std::vector<Token>& tokens,
    std::size_t index
  ) {
    if(!tokenText(tokens, index, "let") ||
       index + 9 >= tokens.size() ||
       tokens[index + 1].kind != TokenKind::identifier ||
       !tokenText(tokens, index + 2, "=") ||
       !tokenText(tokens, index + 3, "sum") ||
       tokens[index + 4].kind != TokenKind::identifier ||
       !tokenText(tokens, index + 5, "in") ||
       !tokenText(tokens, index + 6, "-") ||
       tokens[index + 7].kind != TokenKind::identifier ||
       tokens[index + 8].kind != TokenKind::range ||
       tokens[index + 9].kind != TokenKind::identifier ||
       tokens[index + 7].text != tokens[index + 9].text ||
       !tokenText(tokens, index + 10, "{")) {
      return std::nullopt;
    }
    int depth = 1;
    std::size_t cursor = index + 11;
    while(cursor < tokens.size() && depth > 0) {
      if(tokens[cursor].text == "{") {
        ++depth;
      } else if(tokens[cursor].text == "}") {
        --depth;
      }
      ++cursor;
    }
    if(depth != 0) {
      return std::nullopt;
    }
    ParsedSum out;
    out.bindingName = tokens[index + 1].text;
    out.offsetVariable = tokens[index + 4].text;
    out.radiusConstant = tokens[index + 7].text;
    out.bodyStart = index + 11;
    out.bodyEnd = cursor - 1;
    return out;
  }

  [[nodiscard]] static bool containsSourceRead(
    const std::vector<Token>& tokens,
    std::size_t begin,
    std::size_t end,
    const std::string& source,
    const std::string& coord,
    const std::string& axis,
    const std::string& offset
  ) {
    for(std::size_t i = begin; i + 8 < end; ++i) {
      if(tokenText(tokens, i, source) &&
         tokenText(tokens, i + 1, ".") &&
         tokenText(tokens, i + 2, "read") &&
         tokenText(tokens, i + 3, "(") &&
         tokenText(tokens, i + 4, coord) &&
         tokenText(tokens, i + 5, "+") &&
         tokenText(tokens, i + 6, axis) &&
         tokenText(tokens, i + 7, "*") &&
         tokenText(tokens, i + 8, offset)) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] static std::optional<std::pair<std::string, std::string>> findHelperCall(
    const std::vector<Token>& tokens,
    std::size_t begin,
    std::size_t end,
    const std::string& offset
  ) {
    for(std::size_t i = begin; i + 5 < end; ++i) {
      if(tokens[i].kind == TokenKind::identifier &&
         tokenText(tokens, i + 1, "(") &&
         tokenText(tokens, i + 2, offset) &&
         tokenText(tokens, i + 3, ",") &&
         tokens[i + 4].kind == TokenKind::identifier &&
         tokenText(tokens, i + 5, ")")) {
        return std::make_pair(tokens[i].text, tokens[i + 4].text);
      }
    }
    for(std::size_t i = begin; i + 3 < end; ++i) {
      if(tokens[i].kind == TokenKind::identifier &&
         tokenText(tokens, i + 1, "(") &&
         tokenText(tokens, i + 2, offset) &&
         tokenText(tokens, i + 3, ")")) {
        return std::make_pair(tokens[i].text, std::string{});
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] static bool containsReturnDivide(
    const std::vector<Token>& tokens,
    const std::string& numerator,
    const std::string& denominator
  ) {
    for(std::size_t i = 0; i + 3 < tokens.size(); ++i) {
      if(tokenText(tokens, i, "return") &&
         tokenText(tokens, i + 1, numerator) &&
         tokenText(tokens, i + 2, "/") &&
         tokenText(tokens, i + 3, denominator)) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] static bool containsSequence(
    const std::vector<Token>& tokens,
    std::initializer_list<std::string_view> sequence
  ) {
    if(sequence.size() > tokens.size()) {
      return false;
    }
    for(std::size_t i = 0; i + sequence.size() <= tokens.size(); ++i) {
      std::size_t offset = 0;
      bool matched = true;
      for(const auto text : sequence) {
        if(!tokenText(tokens, i + offset, text)) {
          matched = false;
          break;
        }
        ++offset;
      }
      if(matched) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] static std::string findMaxSecondArgument(
    const std::vector<Token>& tokens,
    const std::string& firstArgument
  ) {
    for(std::size_t i = 0; i + 5 < tokens.size(); ++i) {
      if(tokenText(tokens, i, "max") &&
         tokenText(tokens, i + 1, "(") &&
         tokenText(tokens, i + 2, firstArgument) &&
         tokenText(tokens, i + 3, ",") &&
         tokens[i + 4].kind == TokenKind::identifier &&
         tokenText(tokens, i + 5, ")")) {
        return tokens[i + 4].text;
      }
    }
    return {};
  }

  [[nodiscard]] static bool validateStencilSignature(const PrismStencilDecl& decl) {
    return decl.sourceType.spelling == "image<rgb<f32>>" &&
      decl.coordType.spelling == "pixel_coord" &&
      decl.axisType.spelling == "axis2" &&
      decl.returnType.spelling == "rgb<f32>";
  }

  [[nodiscard]] static bool validateGaussianWeightFunction(const PrismHelperFunctionDecl& decl) {
    if(decl.kind == "constant_one") {
      return decl.offsetType.spelling == "i32" &&
        decl.sigmaParameter.empty() &&
        decl.returnType.spelling == "f32";
    }
    return decl.kind == "gaussian_exp_squared" &&
      decl.offsetType.spelling == "i32" &&
      decl.sigmaType.spelling == "f32" &&
      decl.returnType.spelling == "f32";
  }

  [[nodiscard]] std::string parseTypeSpelling() {
    std::string spelling = expectIdentifier("type");
    if(matchSymbol("<")) {
      spelling += "<";
      int depth = 1;
      while(!atEnd() && depth > 0) {
        if(matchSymbol("<")) {
          spelling += "<";
          ++depth;
        } else if(matchSymbol(">")) {
          --depth;
          spelling += ">";
        } else {
          spelling += advance().text;
        }
      }
    }
    return spelling;
  }

  [[nodiscard]] std::string parseSignedAtom() {
    std::string value;
    if(matchSymbol("-")) {
      value += "-";
    }
    value += expectIdentifierOrNumber("literal or identifier");
    return value;
  }

  [[nodiscard]] std::string parseValueUntilProperty() {
    std::string value;
    int depth = 0;
    while(!atEnd()) {
      if(depth == 0 && checkSymbol("}")) {
        break;
      }
      if(depth == 0 && peek().kind == TokenKind::identifier &&
         peek(1).kind == TokenKind::symbol &&
         peek(1).text == ":" &&
         passPropertyNames().contains(peek().text)) {
        break;
      }
      if(checkSymbol("[") || checkSymbol("(") || checkSymbol("<")) {
        ++depth;
      } else if(checkSymbol("]") || checkSymbol(")") || checkSymbol(">")) {
        --depth;
      }
      value += advance().text;
    }
    return value;
  }

  void skipFunctionLike() {
    while(!atEnd() && !checkSymbol("{")) {
      advance();
    }
    skipFunctionLikeBody();
  }

  void skipFunctionLikeBody() {
    expectSymbol("{");
    skipBlockContent();
  }

  void skipBlockContent() {
    int depth = 1;
    while(!atEnd() && depth > 0) {
      if(matchSymbol("{")) {
        ++depth;
      } else if(matchSymbol("}")) {
        --depth;
      } else {
        advance();
      }
    }
  }

  void validateReferences() {
    for(const auto& pass : module_.passes) {
      if(pass.kind.empty()) {
        diagnostic("phos.prism.pass.kind", "pass '" + pass.name + "' is missing a kind");
      }
      if(pass.axis != "x" && pass.axis != "y") {
        diagnostic("phos.prism.pass.axis", "pass '" + pass.name + "' must use axis x or y");
      }
      if(!resourceNames().contains(pass.input)) {
        diagnostic("phos.prism.pass.input", "pass '" + pass.name + "' input '" + pass.input + "' is undeclared");
      }
      if(!outputResourceNames().contains(pass.output)) {
        diagnostic("phos.prism.pass.output", "pass '" + pass.name + "' output '" + pass.output + "' is not writable");
      }
      if(pass.stencilFunction.empty()) {
        diagnostic("phos.prism.pass.stencil", "pass '" + pass.name + "' is missing a stencil function");
      } else if(!stencilFunctionNames_.contains(pass.stencilFunction)) {
        diagnostic("phos.prism.pass.stencil", "pass '" + pass.name + "' stencil '" + pass.stencilFunction + "' is undeclared");
      } else {
        const auto stencil = stencilDecls_.find(pass.stencilFunction);
        if(stencil != stencilDecls_.end() &&
           !stencil->second.radiusConstant.empty() &&
           pass.radius != stencil->second.radiusConstant) {
          diagnostic(
            "phos.prism.pass.stencil-radius",
            "pass '" + pass.name + "' radius '" + pass.radius +
              "' does not match stencil radius '" + stencil->second.radiusConstant + "'"
          );
        }
      }
      if(!constantNames_.contains(pass.radius) && !parameterNames_.contains(pass.radius)) {
        diagnostic("phos.prism.pass.radius", "pass '" + pass.name + "' radius '" + pass.radius + "' is undeclared");
      }
      if(pass.border.empty()) {
        diagnostic("phos.prism.pass.border", "pass '" + pass.name + "' is missing a border policy");
      }
      if(pass.readExtent.empty()) {
        diagnostic("phos.prism.pass.read-extent", "pass '" + pass.name + "' is missing a read extent");
      }
      if(pass.threadgroup.empty()) {
        diagnostic("phos.prism.pass.threadgroup", "pass '" + pass.name + "' is missing a threadgroup strategy");
      }
      if(pass.localCache.empty()) {
        diagnostic("phos.prism.pass.local-cache", "pass '" + pass.name + "' is missing a local cache contract");
      }
    }
    for(const auto& stencil : module_.stencils) {
      if(!stencil.weightFunction.empty() && !helperFunctionNames_.contains(stencil.weightFunction)) {
        diagnostic(
          "phos.prism.stencil.weight",
          "stencil '" + stencil.name + "' weight function '" + stencil.weightFunction + "' is undeclared"
        );
      }
      if(!stencil.weightParameter.empty() && !parameterNames_.contains(stencil.weightParameter)) {
        diagnostic(
          "phos.prism.stencil.weight-parameter",
          "stencil '" + stencil.name + "' weight parameter '" + stencil.weightParameter + "' is undeclared"
        );
      }
    }
    for(const auto& entry : module_.entries) {
      if(!passNames_.contains(entry.name)) {
        diagnostic("phos.prism.entry", "entry '" + entry.name + "' has no matching pass");
        continue;
      }
      const auto pass = std::find_if(module_.passes.begin(), module_.passes.end(), [&](const auto& candidate) {
        return candidate.name == entry.name;
      });
      if(pass == module_.passes.end()) {
        continue;
      }
      if(entry.stencilFunction != pass->stencilFunction) {
        diagnostic(
          "phos.prism.entry.stencil",
          "entry '" + entry.name + "' calls stencil '" + entry.stencilFunction +
            "' but pass declares '" + pass->stencilFunction + "'"
        );
      }
      if(entry.inputResource != pass->input) {
        diagnostic(
          "phos.prism.entry.input",
          "entry '" + entry.name + "' reads '" + entry.inputResource +
            "' but pass input is '" + pass->input + "'"
        );
      }
      const std::string expectedAxis = pass->axis == "x" ? "axis_x" : pass->axis == "y" ? "axis_y" : "";
      if(entry.axisSymbol != expectedAxis) {
        diagnostic(
          "phos.prism.entry.axis",
          "entry '" + entry.name + "' uses axis '" + entry.axisSymbol +
            "' but pass axis is '" + pass->axis + "'"
        );
      }
    }
  }

  [[nodiscard]] std::unordered_set<std::string> resourceNames() const {
    std::unordered_set<std::string> names = portNames_;
    names.insert(temporaryNames_.begin(), temporaryNames_.end());
    return names;
  }

  [[nodiscard]] std::unordered_set<std::string> outputResourceNames() const {
    std::unordered_set<std::string> names = temporaryNames_;
    for(const auto& port : module_.ports) {
      if(port.name == "output") {
        names.insert(port.name);
      }
    }
    return names;
  }

  [[nodiscard]] static const std::unordered_set<std::string>& passPropertyNames() {
    static const std::unordered_set<std::string> names{
      "axis", "input", "output", "stencil", "radius", "border", "read_extent", "threadgroup", "local_cache"
    };
    return names;
  }

  void diagnostic(std::string code, std::string message) {
    diagnostics_.push_back({ DiagnosticSeverity::error, std::move(code),
      sourceName_.empty() ? std::move(message) : std::string(sourceName_) + ": " + std::move(message),
      peek().offset });
  }

  std::string_view sourceName_;
  std::vector<Token> tokens_;
  std::vector<Diagnostic> diagnostics_;
  std::size_t position_ = 0;
  PrismModule module_;
  std::unordered_set<std::string> constantNames_;
  std::unordered_set<std::string> parameterNames_;
  std::unordered_set<std::string> portNames_;
  std::unordered_set<std::string> temporaryNames_;
  std::unordered_set<std::string> passNames_;
  std::unordered_set<std::string> stencilFunctionNames_;
  std::unordered_set<std::string> helperFunctionNames_;
  std::unordered_map<std::string, PrismStencilDecl> stencilDecls_;
  std::unordered_map<std::string, PrismHelperFunctionDecl> helperDecls_;
};

} // namespace

bool CompileResult::ok() const {
  return diagnostics.empty();
}

bool PrismCompileResult::ok() const {
  return diagnostics.empty();
}

bool PrismSpatialProgramResult::ok() const {
  return diagnostics.empty();
}

bool PrismSpatialExecutablePlanResult::ok() const {
  return diagnostics.empty();
}

bool PrismSpatialMetalSourceResult::ok() const {
  return diagnostics.empty();
}

bool MethodContractResult::ok() const {
  return diagnostics.empty();
}

bool TypedMethodResult::ok() const {
  return diagnostics.empty();
}

CompileResult compileModule(std::string_view sourceName, std::string_view source) {
  std::vector<Diagnostic> diagnostics;
  Lexer lexer(source);
  auto tokens = lexer.lex(diagnostics);
  Parser parser(sourceName, std::move(tokens), std::move(diagnostics));
  auto result = parser.parse();
  result.module.sourceName = std::string(sourceName);
  const auto* data = reinterpret_cast<const std::uint8_t*>(source.data());
  result.module.sourceIdentity =
    digest::blake3PrefixedBase58b12("phs", std::span<const std::uint8_t>(data, source.size()));
  return result;
}

CompileResult compileFile(const std::filesystem::path& path) {
  std::ifstream input(path);
  if(!input) {
    CompileResult result;
    result.diagnostics.push_back({ DiagnosticSeverity::error, "phos.io.open",
      "failed to open Phos source: " + path.string(), 0 });
    return result;
  }
  const std::string source{
    std::istreambuf_iterator<char>(input),
    std::istreambuf_iterator<char>()
  };
  return compileModule(path.string(), source);
}

PrismCompileResult compilePrismModule(std::string_view sourceName, std::string_view source) {
  std::vector<Diagnostic> diagnostics;
  Lexer lexer(source);
  auto tokens = lexer.lex(diagnostics);
  PrismParser parser(sourceName, std::move(tokens), std::move(diagnostics));
  auto result = parser.parse();
  result.module.sourceName = std::string(sourceName);
  result.module.sourceIdentity = digestIdentity("phs", source);
  return result;
}

PrismCompileResult compilePrismFile(const std::filesystem::path& path) {
  std::ifstream input(path);
  if(!input) {
    PrismCompileResult result;
    result.diagnostics.push_back({ DiagnosticSeverity::error, "phos.io.open",
      "failed to open Phos PRISM source: " + path.string(), 0 });
    return result;
  }
  const std::string source{
    std::istreambuf_iterator<char>(input),
    std::istreambuf_iterator<char>()
  };
  return compilePrismModule(path.string(), source);
}

bool ColorProgramLoweringResult::ok() const {
  return diagnostics.empty();
}

namespace {

struct LoweredValue {
  coloragent::ColorProgramTripletValueRef ref;
  coloragent::ColorProgramValueKind kind = coloragent::ColorProgramValueKind::numericTriplet;
  std::string type;
  std::optional<coloragent::ColorProgramTripletParameterRefs> parameterRefs;

  LoweredValue() = default;
  LoweredValue(
    coloragent::ColorProgramTripletValueRef valueRef,
    coloragent::ColorProgramValueKind valueKind,
    std::string valueType,
    std::optional<coloragent::ColorProgramTripletParameterRefs> refs = std::nullopt
  ) : ref(valueRef), kind(valueKind), type(std::move(valueType)), parameterRefs(std::move(refs)) {}
};

struct LowerScope {
  std::unordered_map<std::string, LoweredValue> values;
  std::unordered_map<std::string, std::string> contextAliases;
};

using ActiveMask = std::optional<LoweredValue>;

class ColorProgramBuilder {
public:
  ColorProgramBuilder(coloragent::ColorProgramDomain domain, const Module& module)
    : domain_(domain),
      moduleIdentity_(module.identity),
      sourceName_(module.sourceName),
      sourceIdentity_(module.sourceIdentity) {
    output_.program.label = "phos-lowered-color-program";
    output_.program.inputDomain = domain_;
    output_.program.outputDomain = domain_;
    output_.program.inputValueKind = coloragent::ColorProgramValueKind::colorTriplet;
    output_.program.outputValueKind = coloragent::ColorProgramValueKind::colorTriplet;
  }

  [[nodiscard]] ColorProgramLoweringResult finish() {
    return std::move(output_);
  }

  void setIdentity(std::string identityInput, std::string identity) {
    output_.program.identityInput = std::move(identityInput);
    output_.program.identity = std::move(identity);
  }

  void diagnostic(std::string code, std::string message) {
    output_.diagnostics.push_back({
      DiagnosticSeverity::error,
      std::move(code),
      std::move(message),
      0
    });
  }

  void recordDebugMap(std::size_t index, const Expression& expression, const LoweredValue& value) {
    output_.debugMap.push_back({
      "",
      moduleIdentity_,
      sourceName_,
      sourceIdentity_,
      index,
      expression.canonical,
      expression.type,
      expression.sourceByteStart,
      expression.sourceByteEnd,
      value.ref,
      value.kind
    });
  }

  [[nodiscard]] LoweredValue current(std::string type = "rgb") const {
    return {
      {
        coloragent::ColorProgramTripletLocation::current,
        0
      },
      coloragent::ColorProgramValueKind::colorTriplet,
      std::move(type)
    };
  }

  [[nodiscard]] LoweredValue constant(
    std::string label,
    std::array<double, 3> value,
    std::string type,
    coloragent::ColorProgramParameterBindingKind bindingKind =
      coloragent::ColorProgramParameterBindingKind::constant
  ) {
    const std::string key = constantKey(value, type, bindingKind);
    const auto existing = constants_.find(key);
    if(existing != constants_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentAffineTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = coloragent::ColorProgramValueKind::colorTriplet;
    operation.outputValueKind = kindFor(type);
    operation.source = current().ref;
    operation.destination = destination;
    operation.componentAffine.scale = appendTriplet(operation.label + ".scale", { 0.0, 0.0, 0.0 },
      bindingKind);
    operation.componentAffine.offset = appendTriplet(operation.label + ".offset", value,
      bindingKind);
    const auto parameterRefs = operation.componentAffine.offset;
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type), parameterRefs };
    constants_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue splatParameter(std::string label, double value, std::string type) {
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::scalarSplatTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = coloragent::ColorProgramValueKind::colorTriplet;
    operation.outputValueKind = kindFor(type);
    operation.destination = destination;
    operation.scalarParameter = appendParameter(operation.label, value,
      coloragent::ColorProgramParameterBindingKind::runtime);
    const coloragent::ColorProgramTripletParameterRefs parameterRefs{ {
      operation.scalarParameter,
      operation.scalarParameter,
      operation.scalarParameter
    } };
    output_.program.operations.push_back(operation);
    return { destination, operation.outputValueKind, std::move(type), parameterRefs };
  }

  [[nodiscard]] LoweredValue coerce(std::string label, LoweredValue source, std::string type) {
    if(source.type == type && source.kind == kindFor(type)) {
      return source;
    }
    const std::string key = affineKey(
      source.ref,
      source.kind,
      kindFor(type),
      { 1.0, 1.0, 1.0 },
      { 0.0, 0.0, 0.0 }
    );
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentAffineTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = source.kind;
    operation.outputValueKind = kindFor(type);
    operation.source = source.ref;
    operation.destination = destination;
    operation.componentAffine.scale = appendTriplet(operation.label + ".scale", { 1.0, 1.0, 1.0 },
      coloragent::ColorProgramParameterBindingKind::constant);
    operation.componentAffine.offset = appendTriplet(operation.label + ".offset", { 0.0, 0.0, 0.0 },
      coloragent::ColorProgramParameterBindingKind::constant);
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type), source.parameterRefs };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue unary(
    std::string label,
    coloragent::ColorProgramOperationKind kind,
    LoweredValue source,
    std::string type
  ) {
    const std::string key = unaryKey(kind, source.ref, source.kind, kindFor(type));
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = kind;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = source.kind;
    operation.outputValueKind = kindFor(type);
    operation.source = source.ref;
    operation.destination = destination;
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type) };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue binary(
    std::string label,
    coloragent::ColorProgramOperationKind kind,
    LoweredValue left,
    LoweredValue right,
    std::string type
  ) {
    const std::string key = binaryKey(kind, left.ref, right.ref, left.kind, right.kind, kindFor(type));
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = kind;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = left.kind;
    operation.outputValueKind = kindFor(type);
    operation.source = left.ref;
    operation.destination = destination;
    operation.componentBinary.right = right.ref;
    operation.componentBinary.rightValueKind = right.kind;
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type) };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue multiplyAdd(
    std::string label,
    LoweredValue source,
    LoweredValue right,
    LoweredValue addend,
    std::string type
  ) {
    const std::string key = multiplyAddKey(source, right, addend, kindFor(type));
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentMultiplyAddTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = source.kind;
    operation.outputValueKind = kindFor(type);
    operation.source = source.ref;
    operation.destination = destination;
    operation.componentMultiplyAdd.right = right.ref;
    operation.componentMultiplyAdd.addend = addend.ref;
    operation.componentMultiplyAdd.rightValueKind = right.kind;
    operation.componentMultiplyAdd.addendValueKind = addend.kind;
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type) };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue scaleAround(
    std::string label,
    LoweredValue source,
    LoweredValue center,
    LoweredValue factor,
    std::string type
  ) {
    const std::string key = scaleAroundKey(source, center, factor, kindFor(type));
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentScaleAroundTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = source.kind;
    operation.outputValueKind = kindFor(type);
    operation.source = source.ref;
    operation.destination = destination;
    operation.componentScaleAround.center = center.ref;
    operation.componentScaleAround.factor = factor.ref;
    operation.componentScaleAround.centerValueKind = center.kind;
    operation.componentScaleAround.factorValueKind = factor.kind;
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type) };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue clamp(
    std::string label,
    LoweredValue source,
    std::array<double, 3> minimum,
    std::array<double, 3> maximum,
    std::string type
  ) {
    const std::string key = clampKey(source.ref, source.kind, kindFor(type), minimum, maximum);
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentClampTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = source.kind;
    operation.outputValueKind = kindFor(type);
    operation.source = source.ref;
    operation.destination = destination;
    operation.componentClamp.minimum = appendTriplet(operation.label + ".minimum", minimum,
      coloragent::ColorProgramParameterBindingKind::constant);
    operation.componentClamp.maximum = appendTriplet(operation.label + ".maximum", maximum,
      coloragent::ColorProgramParameterBindingKind::constant);
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type) };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue power(
    std::string label,
    LoweredValue source,
    std::array<double, 3> exponent,
    std::string type
  ) {
    const auto labelCopy = label;
    const std::string key = powerKey(source.ref, source.kind, kindFor(type), exponent);
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentPowerTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = source.kind;
    operation.outputValueKind = kindFor(type);
    operation.source = source.ref;
    operation.destination = destination;
    operation.componentPower.exponent = appendTriplet(labelCopy + ".exponent", exponent,
      coloragent::ColorProgramParameterBindingKind::constant);
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type) };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue power(
    std::string label,
    LoweredValue source,
    coloragent::ColorProgramTripletParameterRefs exponent,
    std::string type
  ) {
    const std::string key = powerKey(source.ref, source.kind, kindFor(type), exponent);
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentPowerTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = source.kind;
    operation.outputValueKind = kindFor(type);
    operation.source = source.ref;
    operation.destination = destination;
    operation.componentPower.exponent = exponent;
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type) };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue smoothstep(
    std::string label,
    LoweredValue source,
    std::array<double, 3> edge0,
    std::array<double, 3> edge1,
    std::string type
  ) {
    const std::string key = smoothstepKey(source.ref, source.kind, kindFor(type), edge0, edge1);
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentSmoothstepTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = source.kind;
    operation.outputValueKind = kindFor(type);
    operation.source = source.ref;
    operation.destination = destination;
    operation.componentSmoothstep.edge0 = appendTriplet(operation.label + ".edge0", edge0,
      coloragent::ColorProgramParameterBindingKind::constant);
    operation.componentSmoothstep.edge1 = appendTriplet(operation.label + ".edge1", edge1,
      coloragent::ColorProgramParameterBindingKind::constant);
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type) };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue swizzle(std::string label, LoweredValue source, std::uint32_t component) {
    const std::string key = swizzleKey(source.ref, source.kind, component);
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentSwizzleTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = source.kind;
    operation.outputValueKind = coloragent::ColorProgramValueKind::numericTriplet;
    operation.source = source.ref;
    operation.destination = destination;
    operation.componentSwizzle.components = { component, component, component };
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, "number" };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue compare(
    std::string label,
    LoweredValue source,
    std::array<double, 3> threshold,
    coloragent::ColorProgramComparisonPredicate predicate,
    std::string type
  ) {
    const std::string key = compareKey(source.ref, source.kind, threshold, predicate);
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentGreaterEqualTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = source.kind;
    operation.outputValueKind = coloragent::ColorProgramValueKind::maskTriplet;
    operation.source = source.ref;
    operation.destination = destination;
    operation.componentGreaterEqual.threshold = appendTriplet(operation.label + ".threshold", threshold,
      coloragent::ColorProgramParameterBindingKind::constant);
    operation.componentGreaterEqual.predicate = predicate;
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type) };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue select(
    std::string label,
    LoweredValue mask,
    LoweredValue falseValue,
    LoweredValue trueValue,
    std::string type
  ) {
    const std::string key = selectKey(mask, falseValue, trueValue, kindFor(type));
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentSelectValueTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = coloragent::ColorProgramValueKind::maskTriplet;
    operation.outputValueKind = kindFor(type);
    operation.source = mask.ref;
    operation.destination = destination;
    operation.componentSelectValue.falseValue = falseValue.ref;
    operation.componentSelectValue.trueValue = trueValue.ref;
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type) };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue construct(
    std::string label,
    LoweredValue first,
    LoweredValue second,
    LoweredValue third,
    std::string type
  ) {
    std::optional<coloragent::ColorProgramTripletParameterRefs> parameterRefs;
    if(first.parameterRefs && second.parameterRefs && third.parameterRefs) {
      parameterRefs = coloragent::ColorProgramTripletParameterRefs{ {
        first.parameterRefs->values[0],
        second.parameterRefs->values[0],
        third.parameterRefs->values[0]
      } };
    }
    auto firstValue = coerce(label + ".first", std::move(first), type);
    auto secondValue = coerce(label + ".second", std::move(second), type);
    auto thirdValue = coerce(label + ".third", std::move(third), type);
    const std::string key = constructKey(firstValue, secondValue, thirdValue, kindFor(type));
    const auto existing = operations_.find(key);
    if(existing != operations_.end()) {
      return existing->second;
    }
    const auto destination = scratch();
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentConstructTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = firstValue.kind;
    operation.outputValueKind = kindFor(type);
    operation.source = firstValue.ref;
    operation.destination = destination;
    operation.componentConstruct.second = secondValue.ref;
    operation.componentConstruct.third = thirdValue.ref;
    operation.componentConstruct.secondValueKind = secondValue.kind;
    operation.componentConstruct.thirdValueKind = thirdValue.kind;
    output_.program.operations.push_back(operation);
    LoweredValue lowered{ destination, operation.outputValueKind, std::move(type), parameterRefs };
    operations_.emplace(std::move(key), lowered);
    return lowered;
  }

  [[nodiscard]] LoweredValue maskNot(std::string label, LoweredValue mask) {
    auto one = constant(label + ".one", { 1.0, 1.0, 1.0 }, "mask3");
    return binary(std::move(label), coloragent::ColorProgramOperationKind::componentSubtractTriplet,
      one, std::move(mask), "mask3");
  }

  [[nodiscard]] LoweredValue maskAnd(std::string label, LoweredValue left, LoweredValue right) {
    return binary(std::move(label), coloragent::ColorProgramOperationKind::componentMultiplyTriplet,
      std::move(left), std::move(right), "mask3");
  }

  void copyToCurrent(std::string label, LoweredValue source, std::string type) {
    coloragent::ColorProgramOperation operation;
    operation.kind = coloragent::ColorProgramOperationKind::componentAffineTriplet;
    operation.label = std::move(label);
    operation.inputDomain = domain_;
    operation.outputDomain = domain_;
    operation.inputValueKind = source.kind;
    operation.outputValueKind = kindFor(type);
    operation.source = source.ref;
    operation.destination = current().ref;
    operation.componentAffine.scale = appendTriplet(operation.label + ".scale", { 1.0, 1.0, 1.0 },
      coloragent::ColorProgramParameterBindingKind::constant);
    operation.componentAffine.offset = appendTriplet(operation.label + ".offset", { 0.0, 0.0, 0.0 },
      coloragent::ColorProgramParameterBindingKind::constant);
    output_.program.operations.push_back(operation);
    output_.program.outputValueKind = operation.outputValueKind;
  }

  [[nodiscard]] static coloragent::ColorProgramValueKind kindFor(const std::string& type) {
    if(type == "rgb" || type == "xyz") {
      return coloragent::ColorProgramValueKind::colorTriplet;
    }
    if(type == "mask3" || type == "bool") {
      return coloragent::ColorProgramValueKind::maskTriplet;
    }
    if(type == "rank3") {
      return coloragent::ColorProgramValueKind::rankTriplet;
    }
    return coloragent::ColorProgramValueKind::numericTriplet;
  }

private:
  [[nodiscard]] coloragent::ColorProgramTripletValueRef scratch() {
    return {
      coloragent::ColorProgramTripletLocation::scratch,
      output_.program.scratchTripletCount++
    };
  }

  [[nodiscard]] coloragent::ColorProgramParameterRef appendParameter(
    std::string name,
    double value,
    coloragent::ColorProgramParameterBindingKind bindingKind
  ) {
    const auto index = static_cast<std::uint32_t>(output_.program.parameters.size());
    output_.program.parameters.push_back({ std::move(name), value, bindingKind });
    output_.parameters.values.push_back(value);
    return { index };
  }

  [[nodiscard]] coloragent::ColorProgramTripletParameterRefs appendTriplet(
    const std::string& name,
    std::array<double, 3> values,
    coloragent::ColorProgramParameterBindingKind bindingKind
  ) {
    return {
      {
        appendParameter(name + ".r", values[0], bindingKind),
        appendParameter(name + ".g", values[1], bindingKind),
        appendParameter(name + ".b", values[2], bindingKind)
      }
    };
  }

  coloragent::ColorProgramDomain domain_;
  std::string moduleIdentity_;
  std::string sourceName_;
  std::string sourceIdentity_;
  ColorProgramLoweringResult output_;
  std::unordered_map<std::string, LoweredValue> constants_;
  std::unordered_map<std::string, LoweredValue> operations_;

  [[nodiscard]] static std::string constantKey(
    const std::array<double, 3>& values,
    const std::string& type,
    coloragent::ColorProgramParameterBindingKind bindingKind
  ) {
    std::ostringstream output;
    output << type << ":binding=" << static_cast<std::uint32_t>(bindingKind);
    for(double value : values) {
      output << ':' << std::hexfloat << value;
    }
    return output.str();
  }

  [[nodiscard]] static std::string affineKey(
    coloragent::ColorProgramTripletValueRef source,
    coloragent::ColorProgramValueKind inputKind,
    coloragent::ColorProgramValueKind outputKind,
    const std::array<double, 3>& scale,
    const std::array<double, 3>& offset
  ) {
    std::ostringstream output;
    output << "affine";
    appendValueRefKey(output, source);
    appendKindKey(output, inputKind);
    appendKindKey(output, outputKind);
    appendTripletKey(output, scale);
    appendTripletKey(output, offset);
    return output.str();
  }

  [[nodiscard]] static std::string unaryKey(
    coloragent::ColorProgramOperationKind kind,
    coloragent::ColorProgramTripletValueRef source,
    coloragent::ColorProgramValueKind inputKind,
    coloragent::ColorProgramValueKind outputKind
  ) {
    std::ostringstream output;
    output << "unary:" << static_cast<int>(kind);
    appendValueRefKey(output, source);
    appendKindKey(output, inputKind);
    appendKindKey(output, outputKind);
    return output.str();
  }

  [[nodiscard]] static std::string binaryKey(
    coloragent::ColorProgramOperationKind kind,
    coloragent::ColorProgramTripletValueRef left,
    coloragent::ColorProgramTripletValueRef right,
    coloragent::ColorProgramValueKind leftKind,
    coloragent::ColorProgramValueKind rightKind,
    coloragent::ColorProgramValueKind outputKind
  ) {
    std::ostringstream output;
    output << "binary:" << static_cast<int>(kind);
    appendValueRefKey(output, left);
    appendValueRefKey(output, right);
    appendKindKey(output, leftKind);
    appendKindKey(output, rightKind);
    appendKindKey(output, outputKind);
    return output.str();
  }

  [[nodiscard]] static std::string multiplyAddKey(
    const LoweredValue& source,
    const LoweredValue& right,
    const LoweredValue& addend,
    coloragent::ColorProgramValueKind outputKind
  ) {
    std::ostringstream output;
    output << "multiply-add";
    appendValueRefKey(output, source.ref);
    appendValueRefKey(output, right.ref);
    appendValueRefKey(output, addend.ref);
    appendKindKey(output, source.kind);
    appendKindKey(output, right.kind);
    appendKindKey(output, addend.kind);
    appendKindKey(output, outputKind);
    return output.str();
  }

  [[nodiscard]] static std::string scaleAroundKey(
    const LoweredValue& source,
    const LoweredValue& center,
    const LoweredValue& factor,
    coloragent::ColorProgramValueKind outputKind
  ) {
    std::ostringstream output;
    output << "scale-around";
    appendValueRefKey(output, source.ref);
    appendValueRefKey(output, center.ref);
    appendValueRefKey(output, factor.ref);
    appendKindKey(output, source.kind);
    appendKindKey(output, center.kind);
    appendKindKey(output, factor.kind);
    appendKindKey(output, outputKind);
    return output.str();
  }

  [[nodiscard]] static std::string clampKey(
    coloragent::ColorProgramTripletValueRef source,
    coloragent::ColorProgramValueKind inputKind,
    coloragent::ColorProgramValueKind outputKind,
    const std::array<double, 3>& minimum,
    const std::array<double, 3>& maximum
  ) {
    std::ostringstream output;
    output << "clamp";
    appendValueRefKey(output, source);
    appendKindKey(output, inputKind);
    appendKindKey(output, outputKind);
    appendTripletKey(output, minimum);
    appendTripletKey(output, maximum);
    return output.str();
  }

  [[nodiscard]] static std::string powerKey(
    coloragent::ColorProgramTripletValueRef source,
    coloragent::ColorProgramValueKind inputKind,
    coloragent::ColorProgramValueKind outputKind,
    const std::array<double, 3>& exponent
  ) {
    std::ostringstream output;
    output << "power";
    appendValueRefKey(output, source);
    appendKindKey(output, inputKind);
    appendKindKey(output, outputKind);
    appendTripletKey(output, exponent);
    return output.str();
  }

  [[nodiscard]] static std::string powerKey(
    coloragent::ColorProgramTripletValueRef source,
    coloragent::ColorProgramValueKind inputKind,
    coloragent::ColorProgramValueKind outputKind,
    const coloragent::ColorProgramTripletParameterRefs& exponent
  ) {
    std::ostringstream output;
    output << "power";
    appendValueRefKey(output, source);
    appendKindKey(output, inputKind);
    appendKindKey(output, outputKind);
    appendParameterRefsKey(output, exponent);
    return output.str();
  }

  [[nodiscard]] static std::string smoothstepKey(
    coloragent::ColorProgramTripletValueRef source,
    coloragent::ColorProgramValueKind inputKind,
    coloragent::ColorProgramValueKind outputKind,
    const std::array<double, 3>& edge0,
    const std::array<double, 3>& edge1
  ) {
    std::ostringstream output;
    output << "smoothstep";
    appendValueRefKey(output, source);
    appendKindKey(output, inputKind);
    appendKindKey(output, outputKind);
    appendTripletKey(output, edge0);
    appendTripletKey(output, edge1);
    return output.str();
  }

  [[nodiscard]] static std::string swizzleKey(
    coloragent::ColorProgramTripletValueRef source,
    coloragent::ColorProgramValueKind inputKind,
    std::uint32_t component
  ) {
    std::ostringstream output;
    output << "swizzle:" << component;
    appendValueRefKey(output, source);
    appendKindKey(output, inputKind);
    return output.str();
  }

  [[nodiscard]] static std::string compareKey(
    coloragent::ColorProgramTripletValueRef source,
    coloragent::ColorProgramValueKind inputKind,
    const std::array<double, 3>& threshold,
    coloragent::ColorProgramComparisonPredicate predicate
  ) {
    std::ostringstream output;
    output << "compare:" << static_cast<int>(predicate);
    appendValueRefKey(output, source);
    appendKindKey(output, inputKind);
    appendTripletKey(output, threshold);
    return output.str();
  }

  [[nodiscard]] static std::string selectKey(
    const LoweredValue& mask,
    const LoweredValue& falseValue,
    const LoweredValue& trueValue,
    coloragent::ColorProgramValueKind outputKind
  ) {
    std::ostringstream output;
    output << "select";
    appendValueRefKey(output, mask.ref);
    appendValueRefKey(output, falseValue.ref);
    appendValueRefKey(output, trueValue.ref);
    appendKindKey(output, mask.kind);
    appendKindKey(output, falseValue.kind);
    appendKindKey(output, trueValue.kind);
    appendKindKey(output, outputKind);
    return output.str();
  }

  [[nodiscard]] static std::string constructKey(
    const LoweredValue& first,
    const LoweredValue& second,
    const LoweredValue& third,
    coloragent::ColorProgramValueKind outputKind
  ) {
    std::ostringstream output;
    output << "construct";
    appendValueRefKey(output, first.ref);
    appendValueRefKey(output, second.ref);
    appendValueRefKey(output, third.ref);
    appendKindKey(output, first.kind);
    appendKindKey(output, second.kind);
    appendKindKey(output, third.kind);
    appendKindKey(output, outputKind);
    return output.str();
  }

  static void appendValueRefKey(std::ostringstream& output, coloragent::ColorProgramTripletValueRef ref) {
    output << ":v" << static_cast<int>(ref.location) << '.' << ref.index;
  }

  static void appendKindKey(std::ostringstream& output, coloragent::ColorProgramValueKind kind) {
    output << ":k" << static_cast<int>(kind);
  }

  static void appendParameterRefsKey(
    std::ostringstream& output,
    const coloragent::ColorProgramTripletParameterRefs& refs
  ) {
    for(const auto& ref : refs.values) {
      output << ":p" << ref.index;
    }
  }

  static void appendTripletKey(std::ostringstream& output, const std::array<double, 3>& values) {
    for(double value : values) {
      output << ':' << std::hexfloat << value;
    }
  }
};

[[nodiscard]] std::optional<double> literalValue(const Expression& expression) {
  if(expression.kind != ExpressionKind::literal) {
    return std::nullopt;
  }
  try {
    std::size_t consumed = 0;
    const double value = std::stod(expression.canonical, &consumed);
    if(consumed != expression.canonical.size()) {
      return std::nullopt;
    }
    return value;
  } catch(const std::exception&) {
    return std::nullopt;
  }
}

class ColorProgramLowerer {
public:
  ColorProgramLowerer(const Module& module, const ColorProgramLoweringOptions& options)
    : module_(module), options_(options), builder_(options.domain, module) {}

  [[nodiscard]] ColorProgramLoweringResult lower() {
    if(!validateContextBindings()) {
      return builder_.finish();
    }
    const FunctionDecl* function = findFunction(options_.entryFunction);
    if(function == nullptr) {
      builder_.diagnostic("phos.lower.entry", "entry function '" + options_.entryFunction + "' was not found");
      return builder_.finish();
    }
    if(function->parameters.size() != 1 || function->parameters[0].type.spelling != function->returnType.spelling ||
       (function->parameters[0].type.spelling != "rgb" && function->parameters[0].type.spelling != "xyz")) {
      builder_.diagnostic("phos.lower.entry-signature", "entry function must be rgb -> rgb or xyz -> xyz");
      return builder_.finish();
    }
    if(function->parameters[0].type.spelling == "xyz" &&
       options_.domain != coloragent::ColorProgramDomain::d50LinearXyz) {
      builder_.diagnostic("phos.lower.domain", "xyz entry functions require the D50 XYZ ColorProgram domain");
      return builder_.finish();
    }
    LowerScope scope;
    scope.values[function->parameters[0].name] = builder_.current(function->parameters[0].type.spelling);
    const auto result = lowerFunctionBody(*function, scope, std::nullopt);
    if(result) {
      const auto output = builder_.coerce("phos.output", *result, function->returnType.spelling);
      builder_.copyToCurrent("phos.copy-output", output, function->returnType.spelling);
    }
    const std::string identityInput = "phos-color-program:" + module_.identity + ":" + options_.entryFunction;
    builder_.setIdentity(identityInput, digestIdentity("cpg", identityInput));
    return builder_.finish();
  }

private:
  [[nodiscard]] const FunctionDecl* findFunction(const std::string& name) const {
    const auto found = std::find_if(module_.functions.begin(), module_.functions.end(), [&](const auto& function) {
      return function.name == name;
    });
    return found == module_.functions.end() ? nullptr : &*found;
  }

  [[nodiscard]] const ConstantDecl* findConstant(const std::string& name) const {
    const auto found = std::find_if(module_.constants.begin(), module_.constants.end(), [&](const auto& constant) {
      return constant.name == name;
    });
    return found == module_.constants.end() ? nullptr : &*found;
  }

  [[nodiscard]] const ParameterDecl* findParameter(const std::string& name) const {
    const auto found = std::find_if(module_.parameters.begin(), module_.parameters.end(), [&](const auto& parameter) {
      return parameter.name == name;
    });
    return found == module_.parameters.end() ? nullptr : &*found;
  }

  [[nodiscard]] const ContextDecl* findContext(const std::string& name) const {
    const auto found = std::find_if(module_.contexts.begin(), module_.contexts.end(), [&](const auto& context) {
      return context.name == name;
    });
    return found == module_.contexts.end() ? nullptr : &*found;
  }

  [[nodiscard]] const StructDecl* findStruct(const std::string& name) const {
    const auto found = std::find_if(module_.structs.begin(), module_.structs.end(), [&](const auto& structDecl) {
      return structDecl.name == name;
    });
    return found == module_.structs.end() ? nullptr : &*found;
  }

  [[nodiscard]] std::optional<double> contextNumber(const std::string& context, const std::string& field) const {
    const auto found = std::find_if(
      options_.contextNumbers.begin(),
      options_.contextNumbers.end(),
      [&](const auto& value) {
        return value.context == context && value.field == field;
      }
    );
    return found == options_.contextNumbers.end() ? std::nullopt : std::optional<double>(found->value);
  }

  [[nodiscard]] bool validateContextBindings() {
    bool ok = true;
    std::unordered_set<std::string> seen;
    std::unordered_set<std::string> supplied;
    for(const auto& value : options_.contextNumbers) {
      const std::string key = value.context + "." + value.field;
      if(!seen.insert(key).second) {
        builder_.diagnostic("phos.lower.context-binding", "context field '" + key + "' is bound more than once");
        ok = false;
      }
      const ContextDecl* context = findContext(value.context);
      if(context == nullptr) {
        builder_.diagnostic("phos.lower.context-binding", "context '" + value.context + "' is not declared");
        ok = false;
      } else if(!contextHasNumberField(*context, value.field)) {
        builder_.diagnostic("phos.lower.context-binding",
          "context field '" + key + "' is not declared as a lowerable number");
        ok = false;
      }
      if(!std::isfinite(value.value)) {
        builder_.diagnostic("phos.lower.context-binding", "context field '" + key + "' is not finite");
        ok = false;
      }
      supplied.insert(key);
    }
    for(const ContextDecl& context : module_.contexts) {
      const StructDecl* structDecl = findStruct(context.type.spelling);
      if(structDecl == nullptr) {
        builder_.diagnostic("phos.lower.context-binding",
          "context '" + context.name + "' type '" + context.type.spelling + "' is not declared");
        ok = false;
        continue;
      }
      for(const Field& field : structDecl->fields) {
        if(field.type.spelling != "number") {
          continue;
        }
        const std::string key = context.name + "." + field.name;
        if(supplied.find(key) == supplied.end()) {
          builder_.diagnostic("phos.lower.context-binding", "context field '" + key + "' is unbound");
          ok = false;
        }
      }
    }
    return ok;
  }

  [[nodiscard]] bool contextHasNumberField(const ContextDecl& context, const std::string& field) const {
    const StructDecl* structDecl = findStruct(context.type.spelling);
    if(structDecl == nullptr) {
      return false;
    }
    const auto found = std::find_if(
      structDecl->fields.begin(),
      structDecl->fields.end(),
      [&](const Field& candidate) {
        return candidate.name == field && candidate.type.spelling == "number";
      }
    );
    return found != structDecl->fields.end();
  }

  [[nodiscard]] std::optional<std::string> contextAlias(const LowerScope& scope, const std::string& name) const {
    if(findContext(name) != nullptr) {
      return name;
    }
    const auto found = scope.contextAliases.find(name);
    return found == scope.contextAliases.end() ? std::nullopt : std::optional<std::string>(found->second);
  }

  [[nodiscard]] std::optional<LoweredValue> lowerFunctionBody(
    const FunctionDecl& function,
    LowerScope scope,
    ActiveMask activeMask
  ) {
    for(const Binding& binding : function.bindings) {
      auto value = lowerExpression(binding.expression, scope, activeMask);
      if(!value) {
        return std::nullopt;
      }
      scope.values[binding.name] = *value;
    }
    if(!function.returnExpression) {
      builder_.diagnostic("phos.lower.return", "function '" + function.name + "' has no return expression");
      return std::nullopt;
    }
    return lowerExpression(*function.returnExpression, scope, activeMask);
  }

  [[nodiscard]] std::optional<LoweredValue> lowerExpression(
    std::size_t index,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    if(index >= module_.expressions.size()) {
      builder_.diagnostic("phos.lower.expression-index", "expression index is out of range");
      return std::nullopt;
    }
    const Expression& expression = module_.expressions[index];
    auto lowered = lowerExpressionCore(expression, scope, activeMask);
    if(lowered) {
      builder_.recordDebugMap(index, expression, *lowered);
    }
    return lowered;
  }

  [[nodiscard]] std::optional<LoweredValue> lowerExpressionCore(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    switch(expression.kind) {
      case ExpressionKind::literal:
        return lowerLiteral(expression);
      case ExpressionKind::value:
        return lowerValue(expression, scope);
      case ExpressionKind::field:
        return lowerField(expression, scope, activeMask);
      case ExpressionKind::call:
        return lowerCall(expression, scope, activeMask);
      case ExpressionKind::unary:
        return lowerUnary(expression, scope, activeMask);
      case ExpressionKind::binary:
        return lowerBinary(expression, scope, activeMask);
      case ExpressionKind::conditional:
        return lowerConditional(expression, scope, activeMask);
    }
    builder_.diagnostic("phos.lower.expression-kind", "unknown expression kind");
    return std::nullopt;
  }

  [[nodiscard]] std::optional<LoweredValue> lowerConditional(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    if(expression.children.size() != 3) {
      builder_.diagnostic("phos.lower.conditional", "conditional expression is malformed");
      return std::nullopt;
    }
    auto condition = lowerExpression(expression.children[0], scope, activeMask);
    if(!condition) {
      return std::nullopt;
    }
    auto falseMask = builder_.maskNot("phos.if.false-mask", *condition);
    auto trueMask = *condition;
    if(activeMask) {
      trueMask = builder_.maskAnd("phos.if.true-active-mask", *activeMask, trueMask);
      falseMask = builder_.maskAnd("phos.if.false-active-mask", *activeMask, falseMask);
    }
    auto trueValue = lowerExpression(expression.children[1], scope, trueMask);
    auto falseValue = lowerExpression(expression.children[2], scope, falseMask);
    if(!trueValue || !falseValue) {
      return std::nullopt;
    }
    return builder_.select("phos.if.select", *condition, *falseValue, *trueValue, expression.type.spelling);
  }

  [[nodiscard]] std::optional<LoweredValue> lowerLiteral(const Expression& expression) {
    const auto value = literalValue(expression);
    if(!value) {
      builder_.diagnostic("phos.lower.literal", "only numeric literals can be lowered");
      return std::nullopt;
    }
    return builder_.constant("phos.literal." + std::to_string(literalCounter_++),
      { *value, *value, *value }, expression.type.spelling);
  }

  [[nodiscard]] std::optional<LoweredValue> lowerValue(const Expression& expression, LowerScope& scope) {
    const auto local = scope.values.find(expression.name);
    if(local != scope.values.end()) {
      return local->second;
    }
    if(const ConstantDecl* constant = findConstant(expression.name); constant != nullptr) {
      auto lowered = lowerExpression(constant->expression, scope, std::nullopt);
      if(lowered) {
        scope.values[expression.name] = *lowered;
      }
      return lowered;
    }
    if(const ParameterDecl* parameter = findParameter(expression.name); parameter != nullptr) {
      const auto existing = loweredParameters_.find(parameter->name);
      if(existing != loweredParameters_.end()) {
        scope.values[expression.name] = existing->second;
        return existing->second;
      }
      const auto value = parameter->defaultExpression
        ? literalValue(module_.expressions[*parameter->defaultExpression])
        : std::optional<double>(0.0);
      if(!value) {
        builder_.diagnostic("phos.lower.parameter", "only literal parameter defaults can be lowered");
        return std::nullopt;
      }
      auto lowered = builder_.splatParameter("phos.parameter." + parameter->name, *value, parameter->type.spelling);
      scope.values[expression.name] = lowered;
      loweredParameters_[parameter->name] = lowered;
      return lowered;
    }
    builder_.diagnostic("phos.lower.value", "value '" + expression.name + "' is not lowerable yet");
    return std::nullopt;
  }

  [[nodiscard]] std::optional<LoweredValue> lowerField(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    const Expression& baseExpression = module_.expressions[expression.children.at(0)];
    if(baseExpression.kind == ExpressionKind::value) {
      if(const auto contextName = contextAlias(scope, baseExpression.name)) {
        const ContextDecl* context = findContext(*contextName);
        if(context == nullptr) {
          builder_.diagnostic("phos.lower.context", "context alias '" + baseExpression.name + "' is invalid");
          return std::nullopt;
        }
        const StructDecl* structDecl = findStruct(context->type.spelling);
        if(structDecl == nullptr) {
          builder_.diagnostic("phos.lower.context", "context '" + context->name + "' type is not lowerable");
          return std::nullopt;
        }
        const auto fieldFound = std::find_if(
          structDecl->fields.begin(),
          structDecl->fields.end(),
          [&](const auto& field) {
            return field.name == expression.name;
          }
        );
        if(fieldFound == structDecl->fields.end() || fieldFound->type.spelling != "number") {
          builder_.diagnostic("phos.lower.context-field",
            "context field '" + context->name + "." + expression.name + "' is not a lowerable number");
          return std::nullopt;
        }
        const auto value = contextNumber(*contextName, expression.name);
        if(!value) {
          builder_.diagnostic("phos.lower.context-field",
            "context field '" + *contextName + "." + expression.name + "' is unbound");
          return std::nullopt;
        }
        return builder_.constant("phos.context." + *contextName + "." + expression.name,
          { *value, *value, *value }, expression.type.spelling,
          coloragent::ColorProgramParameterBindingKind::context);
      }
    }
    auto base = lowerExpression(expression.children.at(0), scope, activeMask);
    if(!base) {
      return std::nullopt;
    }
    if(expression.name == "r" || expression.name == "x") {
      return builder_.swizzle("phos.field." + expression.name, *base, 0);
    }
    if(expression.name == "g" || expression.name == "y") {
      return builder_.swizzle("phos.field." + expression.name, *base, 1);
    }
    if(expression.name == "b" || expression.name == "z") {
      return builder_.swizzle("phos.field." + expression.name, *base, 2);
    }
    builder_.diagnostic("phos.lower.field", "struct field lowering is not implemented yet");
    return std::nullopt;
  }

  [[nodiscard]] std::optional<LoweredValue> lowerUnary(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    auto value = lowerExpression(expression.children.at(0), scope, activeMask);
    if(!value) {
      return std::nullopt;
    }
    if(expression.name == "-") {
      auto zero = builder_.constant("phos.zero", { 0.0, 0.0, 0.0 }, expression.type.spelling);
      return builder_.binary("phos.negate", coloragent::ColorProgramOperationKind::componentSubtractTriplet,
        zero, *value, expression.type.spelling);
    }
    builder_.diagnostic("phos.lower.unary", "unary operation is not lowerable yet");
    return std::nullopt;
  }

  [[nodiscard]] std::optional<LoweredValue> lowerBinary(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    auto left = lowerExpression(expression.children.at(0), scope, activeMask);
    auto right = lowerExpression(expression.children.at(1), scope, activeMask);
    if(!left || !right) {
      return std::nullopt;
    }
    if(expression.name == "+") {
      return builder_.binary("phos.add", coloragent::ColorProgramOperationKind::componentAddTriplet,
        *left, *right, expression.type.spelling);
    }
    if(expression.name == "-") {
      return builder_.binary("phos.subtract", coloragent::ColorProgramOperationKind::componentSubtractTriplet,
        *left, *right, expression.type.spelling);
    }
    if(expression.name == "*") {
      return builder_.binary("phos.multiply", coloragent::ColorProgramOperationKind::componentMultiplyTriplet,
        *left, *right, expression.type.spelling);
    }
    if(expression.name == "/") {
      if(activeMask) {
        right = builder_.select("phos.guard.divide-denominator", *activeMask,
          builder_.constant("phos.guard.divide-one", { 1.0, 1.0, 1.0 }, right->type),
          *right,
          right->type);
      }
      return builder_.binary("phos.divide", coloragent::ColorProgramOperationKind::componentDivideTriplet,
        *left, *right, expression.type.spelling);
    }
    if(expression.name == ">=" || expression.name == ">" || expression.name == "<=" || expression.name == "<") {
      return lowerConstantThresholdComparison(expression, *left, *right);
    }
    if(expression.name == "==" || expression.name == "!=") {
      builder_.diagnostic("phos.lower.comparison", "equality comparison lowering is not implemented yet");
      return std::nullopt;
    }
    builder_.diagnostic("phos.lower.binary", "binary operation '" + expression.name + "' is not lowerable yet");
    return std::nullopt;
  }

  [[nodiscard]] std::optional<LoweredValue> lowerConstantThresholdComparison(
    const Expression& expression,
    LoweredValue left,
    LoweredValue right
  ) {
    if(const auto rightThreshold = constantTriplet(expression.children.at(1))) {
      return builder_.compare("phos.compare." + expression.name, left, *rightThreshold,
        predicateFor(expression.name), expression.type.spelling);
    }
    if(const auto leftThreshold = constantTriplet(expression.children.at(0))) {
      return builder_.compare("phos.compare." + expression.name, right, *leftThreshold,
        reversedPredicateFor(expression.name), expression.type.spelling);
    }
    builder_.diagnostic("phos.lower.comparison", "comparison lowering requires one constant threshold operand");
    return std::nullopt;
  }

  [[nodiscard]] static coloragent::ColorProgramComparisonPredicate predicateFor(const std::string& op) {
    if(op == ">=") return coloragent::ColorProgramComparisonPredicate::greaterEqual;
    if(op == ">") return coloragent::ColorProgramComparisonPredicate::greaterThan;
    if(op == "<=") return coloragent::ColorProgramComparisonPredicate::lessEqual;
    return coloragent::ColorProgramComparisonPredicate::lessThan;
  }

  [[nodiscard]] static coloragent::ColorProgramComparisonPredicate reversedPredicateFor(const std::string& op) {
    if(op == ">=") return coloragent::ColorProgramComparisonPredicate::lessEqual;
    if(op == ">") return coloragent::ColorProgramComparisonPredicate::lessThan;
    if(op == "<=") return coloragent::ColorProgramComparisonPredicate::greaterEqual;
    return coloragent::ColorProgramComparisonPredicate::greaterThan;
  }

  [[nodiscard]] std::optional<LoweredValue> lowerCall(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    if(expression.name == "rgb" || expression.name == "xyz" || expression.name == "vec3") {
      return lowerConstructor(expression, scope, activeMask);
    }
    if(expression.name == "max" || expression.name == "min") {
      return lowerMinMax(expression, scope, activeMask);
    }
    if(expression.name == "clamp") {
      return lowerClamp(expression, scope, activeMask);
    }
    if(expression.name == "sqrt") {
      return lowerUnaryCall(expression, scope, activeMask, coloragent::ColorProgramOperationKind::componentSqrtTriplet);
    }
    if(expression.name == "abs") {
      return lowerUnaryCall(expression, scope, activeMask, coloragent::ColorProgramOperationKind::componentAbsTriplet);
    }
    if(expression.name == "exp") {
      return lowerUnaryCall(expression, scope, activeMask, coloragent::ColorProgramOperationKind::componentExpTriplet);
    }
    if(expression.name == "pow") {
      return lowerPower(expression, scope, activeMask);
    }
    if(expression.name == "smoothstep") {
      return lowerSmoothstep(expression, scope, activeMask);
    }
    if(expression.name == "dot") {
      return lowerDot(expression, scope, activeMask);
    }
    if(expression.name == "length") {
      return lowerUnaryCall(expression, scope, activeMask, coloragent::ColorProgramOperationKind::vectorLengthTriplet);
    }
    if(expression.name == "component_rank") {
      return lowerUnaryCall(expression, scope, activeMask, coloragent::ColorProgramOperationKind::stableRankTriplet);
    }
    if(expression.name == "select") {
      return lowerSelect(expression, scope, activeMask);
    }
    if(const FunctionDecl* function = findFunction(expression.name); function != nullptr) {
      return lowerFunctionCall(*function, expression, scope, activeMask);
    }
    builder_.diagnostic("phos.lower.call", "call '" + expression.name + "' is not lowerable yet");
    return std::nullopt;
  }

  [[nodiscard]] std::optional<LoweredValue> lowerConstructor(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    std::array<double, 3> constants{};
    bool allConstants = true;
    std::optional<LoweredValue> sameDynamic;
    bool allSameDynamic = true;
    for(std::size_t i = 0; i < 3; ++i) {
      const auto constant = constantScalar(expression.children[i]);
      if(constant) {
        constants[i] = *constant;
        allSameDynamic = false;
        continue;
      }
      allConstants = false;
      auto lowered = lowerExpression(expression.children[i], scope, activeMask);
      if(!lowered) {
        return std::nullopt;
      }
      if(!sameDynamic) {
        sameDynamic = lowered;
      } else if(sameDynamic->ref.location != lowered->ref.location || sameDynamic->ref.index != lowered->ref.index) {
        allSameDynamic = false;
      }
    }
    if(allConstants) {
      return builder_.constant("phos.constructor", constants, expression.type.spelling);
    }
    if(allSameDynamic && sameDynamic) {
      return builder_.coerce("phos.constructor-coerce", *sameDynamic, expression.type.spelling);
    }
    std::array<LoweredValue, 3> values{
      builder_.constant("phos.constructor.default.0", { constants[0], constants[0], constants[0] }, "number"),
      builder_.constant("phos.constructor.default.1", { constants[1], constants[1], constants[1] }, "number"),
      builder_.constant("phos.constructor.default.2", { constants[2], constants[2], constants[2] }, "number")
    };
    for(std::size_t i = 0; i < 3; ++i) {
      if(constantScalar(expression.children[i])) {
        continue;
      }
      auto lowered = lowerExpression(expression.children[i], scope, activeMask);
      if(!lowered) {
        return std::nullopt;
      }
      values[i] = *lowered;
    }
    return builder_.construct("phos.constructor", values[0], values[1], values[2], expression.type.spelling);
  }

  [[nodiscard]] std::optional<double> constantScalar(std::size_t expressionIndex) const {
    if(expressionIndex >= module_.expressions.size()) {
      return std::nullopt;
    }
    const Expression& expression = module_.expressions[expressionIndex];
    if(const auto value = literalValue(expression)) {
      return value;
    }
    if(expression.kind == ExpressionKind::value) {
      const ConstantDecl* constant = findConstant(expression.name);
      if(constant == nullptr) {
        return std::nullopt;
      }
      return constantScalar(constant->expression);
    }
    if(expression.kind == ExpressionKind::unary && expression.name == "-" && expression.children.size() == 1) {
      const auto value = constantScalar(expression.children[0]);
      return value ? std::optional<double>(-*value) : std::nullopt;
    }
    if(expression.kind == ExpressionKind::binary && expression.children.size() == 2) {
      const auto left = constantScalar(expression.children[0]);
      const auto right = constantScalar(expression.children[1]);
      if(!left || !right) {
        return std::nullopt;
      }
      if(expression.name == "+") {
        return *left + *right;
      }
      if(expression.name == "-") {
        return *left - *right;
      }
      if(expression.name == "*") {
        return *left * *right;
      }
      if(expression.name == "/" && *right != 0.0) {
        return *left / *right;
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<std::array<double, 3>> constantTriplet(std::size_t expressionIndex) const {
    if(expressionIndex >= module_.expressions.size()) {
      return std::nullopt;
    }
    const Expression& expression = module_.expressions[expressionIndex];
    if(const auto scalar = constantScalar(expressionIndex)) {
      return std::array<double, 3>{ *scalar, *scalar, *scalar };
    }
    if(expression.kind != ExpressionKind::call || expression.children.size() != 3 ||
      (expression.name != "rgb" && expression.name != "xyz" && expression.name != "vec3")) {
      return std::nullopt;
    }
    std::array<double, 3> values{};
    for(std::size_t i = 0; i < 3; ++i) {
      const auto value = constantScalar(expression.children[i]);
      if(!value) {
        return std::nullopt;
      }
      values[i] = *value;
    }
    return values;
  }

  [[nodiscard]] std::optional<LoweredValue> lowerMinMax(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    if(expression.children.size() == 2) {
      auto left = lowerExpression(expression.children[0], scope, activeMask);
      auto right = lowerExpression(expression.children[1], scope, activeMask);
      if(!left || !right) {
        return std::nullopt;
      }
      auto sum = builder_.binary("phos.minmax.sum", coloragent::ColorProgramOperationKind::componentAddTriplet,
        *left, *right, expression.type.spelling);
      auto diff = builder_.binary("phos.minmax.diff", coloragent::ColorProgramOperationKind::componentSubtractTriplet,
        *left, *right, expression.type.spelling);
      auto absDiff = builder_.unary("phos.minmax.abs-diff",
        coloragent::ColorProgramOperationKind::componentAbsTriplet, diff, expression.type.spelling);
      auto signedAbsDiff = expression.name == "max"
        ? absDiff
        : builder_.binary("phos.minmax.neg-abs-diff",
          coloragent::ColorProgramOperationKind::componentSubtractTriplet,
          builder_.constant("phos.minmax.zero", { 0.0, 0.0, 0.0 }, expression.type.spelling),
          absDiff,
          expression.type.spelling);
      auto numerator = builder_.binary("phos.minmax.numerator",
        coloragent::ColorProgramOperationKind::componentAddTriplet,
        sum,
        signedAbsDiff,
        expression.type.spelling);
      return builder_.binary("phos.minmax.half",
        coloragent::ColorProgramOperationKind::componentMultiplyTriplet,
        numerator,
        builder_.constant("phos.minmax.half-constant", { 0.5, 0.5, 0.5 }, "number"),
        expression.type.spelling);
    }
    if(expression.children.size() != 1) {
      builder_.diagnostic("phos.lower.minmax", "min/max lowering expects one or two operands");
      return std::nullopt;
    }
    auto source = lowerExpression(expression.children[0], scope, activeMask);
    if(!source) {
      return std::nullopt;
    }
    return builder_.unary(
      expression.name == "max" ? "phos.horizontal-max" : "phos.horizontal-min",
      expression.name == "max" ? coloragent::ColorProgramOperationKind::horizontalMaxTriplet :
        coloragent::ColorProgramOperationKind::horizontalMinTriplet,
      *source,
      expression.type.spelling
    );
  }

  [[nodiscard]] std::optional<LoweredValue> lowerDot(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    auto left = lowerExpression(expression.children.at(0), scope, activeMask);
    auto right = lowerExpression(expression.children.at(1), scope, activeMask);
    if(!left || !right) {
      return std::nullopt;
    }
    auto multiplied = builder_.binary(
      "phos.dot.multiply",
      coloragent::ColorProgramOperationKind::componentMultiplyTriplet,
      *left,
      *right,
      "vec3"
    );
    return builder_.unary(
      "phos.dot.horizontal-sum",
      coloragent::ColorProgramOperationKind::horizontalSumTriplet,
      multiplied,
      expression.type.spelling
    );
  }

  [[nodiscard]] std::optional<LoweredValue> lowerClamp(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    auto source = lowerExpression(expression.children.at(0), scope, activeMask);
    if(!source) {
      return std::nullopt;
    }
    const auto minValue = constantTriplet(expression.children.at(1));
    const auto maxValue = constantTriplet(expression.children.at(2));
    if(!minValue || !maxValue) {
      builder_.diagnostic("phos.lower.clamp", "only constant clamp bounds are implemented yet");
      return std::nullopt;
    }
    return builder_.clamp("phos.clamp", *source, *minValue, *maxValue, expression.type.spelling);
  }

  [[nodiscard]] std::optional<LoweredValue> lowerUnaryCall(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask,
    coloragent::ColorProgramOperationKind kind
  ) {
    auto source = lowerExpression(expression.children.at(0), scope, activeMask);
    if(!source) {
      return std::nullopt;
    }
    if(activeMask && kind == coloragent::ColorProgramOperationKind::componentSqrtTriplet) {
      source = builder_.select("phos.guard.sqrt-source", *activeMask,
        builder_.constant("phos.guard.sqrt-zero", { 0.0, 0.0, 0.0 }, source->type),
        *source,
        source->type);
    }
    return builder_.unary("phos." + expression.name, kind, *source, expression.type.spelling);
  }

  [[nodiscard]] std::optional<LoweredValue> lowerPower(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    auto source = lowerExpression(expression.children.at(0), scope, activeMask);
    const auto exponent = constantTriplet(expression.children.at(1));
    std::optional<LoweredValue> exponentValue;
    if(!exponent) {
      exponentValue = lowerExpression(expression.children.at(1), scope, std::nullopt);
    }
    if(!source) {
      return std::nullopt;
    }
    if(!exponent && (!exponentValue || !exponentValue->parameterRefs)) {
      builder_.diagnostic("phos.lower.pow",
        "pow exponent must be a constant or parameter-backed triplet: " + expression.canonical);
      return std::nullopt;
    }
    if(activeMask) {
      source = builder_.select("phos.guard.pow-source", *activeMask,
        builder_.constant("phos.guard.pow-zero", { 0.0, 0.0, 0.0 }, source->type),
        *source,
        source->type);
    }
    if(exponent) {
      return builder_.power("phos.pow", *source, *exponent, expression.type.spelling);
    }
    return builder_.power("phos.pow", *source, *exponentValue->parameterRefs, expression.type.spelling);
  }

  [[nodiscard]] std::optional<LoweredValue> lowerSmoothstep(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    const auto edge0 = constantTriplet(expression.children.at(0));
    const auto edge1 = constantTriplet(expression.children.at(1));
    auto source = lowerExpression(expression.children.at(2), scope, activeMask);
    if(!source || !edge0 || !edge1) {
      builder_.diagnostic("phos.lower.smoothstep", "only constant smoothstep edges are implemented yet");
      return std::nullopt;
    }
    return builder_.smoothstep("phos.smoothstep", *source, *edge0, *edge1, expression.type.spelling);
  }

  [[nodiscard]] std::optional<LoweredValue> lowerSelect(
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    auto mask = lowerExpression(expression.children.at(0), scope, activeMask);
    auto trueValue = lowerExpression(expression.children.at(1), scope, activeMask);
    auto falseValue = lowerExpression(expression.children.at(2), scope, activeMask);
    if(!mask || !trueValue || !falseValue) {
      return std::nullopt;
    }
    return builder_.select("phos.select", *mask, *falseValue, *trueValue, expression.type.spelling);
  }

  [[nodiscard]] std::optional<LoweredValue> lowerFunctionCall(
    const FunctionDecl& function,
    const Expression& expression,
    LowerScope& scope,
    ActiveMask activeMask
  ) {
    if(function.name == "scale_around" && expression.children.size() == 3) {
      auto source = lowerExpression(expression.children[0], scope, activeMask);
      auto center = lowerExpression(expression.children[1], scope, activeMask);
      auto factor = lowerExpression(expression.children[2], scope, activeMask);
      if(!source || !center || !factor) {
        return std::nullopt;
      }
      return builder_.scaleAround(
        "phos.call.scale-around",
        *source,
        *center,
        *factor,
        function.returnType.spelling
      );
    }
    if(function.name == "multiply_add" && expression.children.size() == 3) {
      auto source = lowerExpression(expression.children[0], scope, activeMask);
      auto multiplier = lowerExpression(expression.children[1], scope, activeMask);
      auto addend = lowerExpression(expression.children[2], scope, activeMask);
      if(!source || !multiplier || !addend) {
        return std::nullopt;
      }
      return builder_.multiplyAdd(
        "phos.call.multiply-add",
        *source,
        *multiplier,
        *addend,
        function.returnType.spelling
      );
    }
    LowerScope callScope;
    for(std::size_t i = 0; i < expression.children.size(); ++i) {
      const Expression& argument = module_.expressions[expression.children[i]];
      if(argument.kind == ExpressionKind::value) {
        if(const auto alias = contextAlias(scope, argument.name)) {
          callScope.contextAliases[function.parameters[i].name] = *alias;
          continue;
        }
      }
      auto arg = lowerExpression(expression.children[i], scope, activeMask);
      if(!arg) {
        return std::nullopt;
      }
      callScope.values[function.parameters[i].name] = *arg;
    }
    return lowerFunctionBody(function, callScope, activeMask);
  }

  [[nodiscard]] static std::string digestIdentity(std::string_view prefix, std::string_view text) {
    const auto* data = reinterpret_cast<const std::uint8_t*>(text.data());
    return digest::blake3PrefixedBase58b12(prefix, std::span<const std::uint8_t>(data, text.size()));
  }

  const Module& module_;
  ColorProgramLoweringOptions options_;
  ColorProgramBuilder builder_;
  std::unordered_map<std::string, LoweredValue> loweredParameters_;
  std::size_t literalCounter_ = 0;
};

std::string phosDigestIdentity(std::string_view prefix, std::string_view text) {
  const auto* data = reinterpret_cast<const std::uint8_t*>(text.data());
  return digest::blake3PrefixedBase58b12(prefix, std::span<const std::uint8_t>(data, text.size()));
}

std::string phosCborDigestIdentity(
  std::string_view prefix,
  const ocl::resource::MessagePackValue& preimage
) {
  const auto bytes = ocl::resource::encodeDeterministicCbor(preimage);
  return digest::blake3PrefixedBase58b12(prefix, std::span<const std::uint8_t>(bytes));
}

ocl::resource::MessagePackValue makeCborFloat(double value) {
  if(!std::isfinite(value)) {
    throw std::invalid_argument("non-finite Phos identity float");
  }
  ocl::resource::MessagePackValue out = ocl::resource::MessagePackValue::makeNil();
  out.type = ocl::resource::MessagePackValueType::floating;
  out.floating = value;
  return out;
}

ocl::resource::MessagePackValue makeCanonicalNumberValue(const std::string& value) {
  char* end = nullptr;
  const double parsed = std::strtod(value.c_str(), &end);
  if(end == nullptr || *end != '\0') {
    return ocl::resource::MessagePackValue::makeString(value);
  }
  return makeCborFloat(parsed);
}

ocl::resource::MessagePackValue makeDependencyIdentityValue(const Dependency& dependency) {
  return ocl::resource::MessagePackValue::makeMap({
    { "kind", ocl::resource::MessagePackValue::makeUnsigned(static_cast<std::uint64_t>(dependency.kind)) },
    { "name", ocl::resource::MessagePackValue::makeString(dependency.name) },
    { "type", ocl::resource::MessagePackValue::makeString(dependency.type.spelling) }
  });
}

std::vector<ocl::resource::MessagePackValue> makeDependencyIdentityValues(
  const std::vector<Dependency>& dependencies
) {
  std::vector<ocl::resource::MessagePackValue> values;
  values.reserve(dependencies.size());
  for(const auto& dependency : dependencies) {
    values.push_back(makeDependencyIdentityValue(dependency));
  }
  return values;
}

ocl::resource::MessagePackValue makePrismConstantIdentityValue(const PrismConstantDecl& constant) {
  return ocl::resource::MessagePackValue::makeMap({
    { "name", ocl::resource::MessagePackValue::makeString(constant.name) },
    { "type", ocl::resource::MessagePackValue::makeString(constant.type.spelling) },
    { "value", makeCanonicalNumberValue(constant.canonicalValue) }
  });
}

ocl::resource::MessagePackValue makePrismParameterIdentityValue(const ParameterDecl& parameter) {
  std::vector<std::pair<std::string, ocl::resource::MessagePackValue>> fields{
    { "name", ocl::resource::MessagePackValue::makeString(parameter.name) },
    { "type", ocl::resource::MessagePackValue::makeString(parameter.type.spelling) },
    { "default", makeCanonicalNumberValue(parameter.canonicalDefault) }
  };
  if(parameter.canonicalMin && parameter.canonicalMax) {
    fields.push_back({ "min", makeCanonicalNumberValue(*parameter.canonicalMin) });
    fields.push_back({ "max", makeCanonicalNumberValue(*parameter.canonicalMax) });
  }
  return ocl::resource::MessagePackValue::makeMap(std::move(fields));
}

ocl::resource::MessagePackValue makePrismResourceIdentityValue(const PrismProgramResource& resource) {
  return ocl::resource::MessagePackValue::makeMap({
    { "kind", ocl::resource::MessagePackValue::makeUnsigned(static_cast<std::uint64_t>(resource.kind)) },
    { "name", ocl::resource::MessagePackValue::makeString(resource.name) },
    { "type", ocl::resource::MessagePackValue::makeString(resource.type.spelling) },
    { "transfer", ocl::resource::MessagePackValue::makeString(resource.transfer) },
    { "range", ocl::resource::MessagePackValue::makeString(resource.range) },
    { "lifetime", ocl::resource::MessagePackValue::makeString(resource.lifetime) }
  });
}

ocl::resource::MessagePackValue makePrismPassIdentityValue(const PrismProgramPass& pass) {
  return ocl::resource::MessagePackValue::makeMap({
    { "index", ocl::resource::MessagePackValue::makeUnsigned(pass.index) },
    { "name", ocl::resource::MessagePackValue::makeString(pass.name) },
    { "kind", ocl::resource::MessagePackValue::makeString(pass.kind) },
    { "entry", ocl::resource::MessagePackValue::makeString(pass.entry) },
    { "axis", ocl::resource::MessagePackValue::makeString(pass.axis) },
    { "input_resource", ocl::resource::MessagePackValue::makeString(pass.inputResource) },
    { "output_resource", ocl::resource::MessagePackValue::makeString(pass.outputResource) },
    { "stencil_function", ocl::resource::MessagePackValue::makeString(pass.stencilFunction) },
    { "radius_constant", ocl::resource::MessagePackValue::makeString(pass.radiusConstant) },
    { "border", ocl::resource::MessagePackValue::makeString(pass.border) },
    { "read_extent", ocl::resource::MessagePackValue::makeString(pass.readExtent) },
    { "threadgroup", ocl::resource::MessagePackValue::makeString(pass.threadgroup) },
    { "local_cache", ocl::resource::MessagePackValue::makeString(pass.localCache) }
  });
}

ocl::resource::MessagePackValue makePrismProgramParameterIdentityValue(const PrismProgramParameter& parameter) {
  std::vector<std::pair<std::string, ocl::resource::MessagePackValue>> fields{
    { "name", ocl::resource::MessagePackValue::makeString(parameter.name) },
    { "type", ocl::resource::MessagePackValue::makeString(parameter.type.spelling) },
    { "default", makeCanonicalNumberValue(parameter.canonicalDefault) }
  };
  if(parameter.canonicalMin && parameter.canonicalMax) {
    fields.push_back({ "min", makeCanonicalNumberValue(*parameter.canonicalMin) });
    fields.push_back({ "max", makeCanonicalNumberValue(*parameter.canonicalMax) });
  }
  return ocl::resource::MessagePackValue::makeMap(std::move(fields));
}

ocl::resource::MessagePackValue makePrismStencilIdentityValue(const PrismProgramStencil& stencil) {
  return ocl::resource::MessagePackValue::makeMap({
    { "name", ocl::resource::MessagePackValue::makeString(stencil.name) },
    { "source_parameter", ocl::resource::MessagePackValue::makeString(stencil.sourceParameter) },
    { "source_type", ocl::resource::MessagePackValue::makeString(stencil.sourceType.spelling) },
    { "coord_parameter", ocl::resource::MessagePackValue::makeString(stencil.coordParameter) },
    { "coord_type", ocl::resource::MessagePackValue::makeString(stencil.coordType.spelling) },
    { "axis_parameter", ocl::resource::MessagePackValue::makeString(stencil.axisParameter) },
    { "axis_type", ocl::resource::MessagePackValue::makeString(stencil.axisType.spelling) },
    { "return_type", ocl::resource::MessagePackValue::makeString(stencil.returnType.spelling) },
    { "offset_variable", ocl::resource::MessagePackValue::makeString(stencil.offsetVariable) },
    { "radius_constant", ocl::resource::MessagePackValue::makeString(stencil.radiusConstant) },
    { "weight_function", ocl::resource::MessagePackValue::makeString(stencil.weightFunction) },
    { "weight_parameter", ocl::resource::MessagePackValue::makeString(stencil.weightParameter) },
    { "reads_source", ocl::resource::MessagePackValue::makeBool(stencil.readsSource) },
    { "normalizes", ocl::resource::MessagePackValue::makeBool(stencil.normalizes) }
  });
}

ocl::resource::MessagePackValue makePrismHelperFunctionIdentityValue(const PrismProgramHelperFunction& function) {
  return ocl::resource::MessagePackValue::makeMap({
    { "name", ocl::resource::MessagePackValue::makeString(function.name) },
    { "kind", ocl::resource::MessagePackValue::makeString(function.kind) },
    { "offset_parameter", ocl::resource::MessagePackValue::makeString(function.offsetParameter) },
    { "offset_type", ocl::resource::MessagePackValue::makeString(function.offsetType.spelling) },
    { "sigma_parameter", ocl::resource::MessagePackValue::makeString(function.sigmaParameter) },
    { "sigma_type", ocl::resource::MessagePackValue::makeString(function.sigmaType.spelling) },
    { "return_type", ocl::resource::MessagePackValue::makeString(function.returnType.spelling) },
    { "epsilon_constant", makeCanonicalNumberValue(function.epsilonConstant) }
  });
}

ocl::resource::MessagePackValue makePrismResourceSlotIdentityValue(const PrismSpatialResourceSlot& resource) {
  return ocl::resource::MessagePackValue::makeMap({
    { "slot", ocl::resource::MessagePackValue::makeUnsigned(resource.slot) },
    { "kind", ocl::resource::MessagePackValue::makeUnsigned(static_cast<std::uint64_t>(resource.kind)) },
    { "name", ocl::resource::MessagePackValue::makeString(resource.name) },
    { "type", ocl::resource::MessagePackValue::makeString(resource.type.spelling) },
    { "transfer", ocl::resource::MessagePackValue::makeString(resource.transfer) },
    { "range", ocl::resource::MessagePackValue::makeString(resource.range) },
    { "lifetime", ocl::resource::MessagePackValue::makeString(resource.lifetime) }
  });
}

ocl::resource::MessagePackValue makePrismPassScheduleIdentityValue(const PrismSpatialPassSchedule& pass) {
  return ocl::resource::MessagePackValue::makeMap({
    { "index", ocl::resource::MessagePackValue::makeUnsigned(pass.index) },
    { "name", ocl::resource::MessagePackValue::makeString(pass.name) },
    { "kind", ocl::resource::MessagePackValue::makeString(pass.kind) },
    { "entry", ocl::resource::MessagePackValue::makeString(pass.entry) },
    { "input_slot", ocl::resource::MessagePackValue::makeUnsigned(pass.inputSlot) },
    { "output_slot", ocl::resource::MessagePackValue::makeUnsigned(pass.outputSlot) },
    { "axis", ocl::resource::MessagePackValue::makeString(pass.axis) },
    { "stencil_function", ocl::resource::MessagePackValue::makeString(pass.stencilFunction) },
    { "radius_constant", ocl::resource::MessagePackValue::makeString(pass.radiusConstant) },
    { "radius", ocl::resource::MessagePackValue::makeSigned(pass.radius) },
    { "halo_left", ocl::resource::MessagePackValue::makeSigned(pass.haloLeft) },
    { "halo_right", ocl::resource::MessagePackValue::makeSigned(pass.haloRight) },
    { "halo_top", ocl::resource::MessagePackValue::makeSigned(pass.haloTop) },
    { "halo_bottom", ocl::resource::MessagePackValue::makeSigned(pass.haloBottom) },
    { "border", ocl::resource::MessagePackValue::makeString(pass.border) },
    { "threadgroup", ocl::resource::MessagePackValue::makeString(pass.threadgroup) },
    { "local_cache", ocl::resource::MessagePackValue::makeString(pass.localCache) }
  });
}

ocl::resource::MessagePackValue makePrismPassBindingIdentityValue(const PrismSpatialPassBinding& binding) {
  return ocl::resource::MessagePackValue::makeMap({
    { "pass_index", ocl::resource::MessagePackValue::makeUnsigned(binding.passIndex) },
    { "stencil_function", ocl::resource::MessagePackValue::makeString(binding.stencilFunction) },
    { "helper_function", ocl::resource::MessagePackValue::makeString(binding.helperFunction) },
    { "weight_parameter", ocl::resource::MessagePackValue::makeString(binding.weightParameter) },
    { "has_weight_parameter", ocl::resource::MessagePackValue::makeBool(binding.hasWeightParameter) },
    { "weight_parameter_slot", ocl::resource::MessagePackValue::makeUnsigned(binding.weightParameterSlot) },
    { "input_slot", ocl::resource::MessagePackValue::makeUnsigned(binding.inputSlot) },
    { "output_slot", ocl::resource::MessagePackValue::makeUnsigned(binding.outputSlot) },
    { "radius_constant", ocl::resource::MessagePackValue::makeString(binding.radiusConstant) },
    { "radius", ocl::resource::MessagePackValue::makeSigned(binding.radius) }
  });
}

ocl::resource::MessagePackValue makePrismMetalFunctionIdentityValue(const PrismSpatialMetalFunction& function) {
  return ocl::resource::MessagePackValue::makeMap({
    { "pass_index", ocl::resource::MessagePackValue::makeUnsigned(function.passIndex) },
    { "pass_name", ocl::resource::MessagePackValue::makeString(function.passName) },
    { "axis", ocl::resource::MessagePackValue::makeString(function.axis) },
    { "function_name", ocl::resource::MessagePackValue::makeString(function.functionName) },
    { "stencil_function", ocl::resource::MessagePackValue::makeString(function.stencilFunction) },
    { "input_slot", ocl::resource::MessagePackValue::makeUnsigned(function.inputSlot) },
    { "output_slot", ocl::resource::MessagePackValue::makeUnsigned(function.outputSlot) },
    { "radius", ocl::resource::MessagePackValue::makeSigned(function.radius) },
    { "threadgroup_width", ocl::resource::MessagePackValue::makeUnsigned(function.threadgroupWidth) },
    { "threadgroup_height", ocl::resource::MessagePackValue::makeUnsigned(function.threadgroupHeight) },
    { "threadgroup_local_memory_bytes", ocl::resource::MessagePackValue::makeUnsigned(function.threadgroupLocalMemoryBytes) },
    { "uses_threadgroup_local_cache", ocl::resource::MessagePackValue::makeBool(function.usesThreadgroupLocalCache) }
  });
}

ocl::resource::MessagePackValue makePrismMetalTargetContractValue(const PrismSpatialMetalTargetContract& target) {
  return ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString(target.schema) },
    { "identity", ocl::resource::MessagePackValue::makeString(target.identity) },
    { "backend", ocl::resource::MessagePackValue::makeString(target.backend) },
    { "max_threadgroup_local_memory_bytes", ocl::resource::MessagePackValue::makeUnsigned(target.maxThreadgroupLocalMemoryBytes) },
    { "default_threadgroup_width", ocl::resource::MessagePackValue::makeUnsigned(target.defaultThreadgroupWidth) },
    { "default_threadgroup_height", ocl::resource::MessagePackValue::makeUnsigned(target.defaultThreadgroupHeight) },
    { "pixel_storage_bytes", ocl::resource::MessagePackValue::makeUnsigned(target.pixelStorageBytes) }
  });
}

ocl::resource::MessagePackValue makePrismMetalPackageValue(const PrismSpatialMetalPackage& package) {
  std::vector<ocl::resource::MessagePackValue> resources;
  resources.reserve(package.resources.size());
  for(const auto& resource : package.resources) {
    resources.push_back(makePrismResourceSlotIdentityValue(resource));
  }
  std::vector<ocl::resource::MessagePackValue> functions;
  functions.reserve(package.functions.size());
  for(const auto& function : package.functions) {
    functions.push_back(makePrismMetalFunctionIdentityValue(function));
  }
  return ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString(package.schema) },
    { "identity", ocl::resource::MessagePackValue::makeString(package.identity) },
    { "backend", ocl::resource::MessagePackValue::makeString(package.backend) },
    { "executable_plan_identity", ocl::resource::MessagePackValue::makeString(package.executablePlanIdentity) },
    { "target_contract_identity", ocl::resource::MessagePackValue::makeString(package.targetContractIdentity) },
    { "generated_program_identity", ocl::resource::MessagePackValue::makeString(package.generatedProgramIdentity) },
    { "source_identity", ocl::resource::MessagePackValue::makeString(package.sourceIdentity) },
    { "source_bytes", ocl::resource::MessagePackValue::makeBinary(package.sourceBytes) },
    { "resources", ocl::resource::MessagePackValue::makeArray(std::move(resources)) },
    { "functions", ocl::resource::MessagePackValue::makeArray(std::move(functions)) },
    { "resource_buffer_count", ocl::resource::MessagePackValue::makeUnsigned(package.resourceBufferCount) },
    { "parameter_buffer_index", ocl::resource::MessagePackValue::makeUnsigned(package.parameterBufferIndex) },
    { "uniforms_buffer_index", ocl::resource::MessagePackValue::makeUnsigned(package.uniformsBufferIndex) },
    { "target_max_threadgroup_local_memory_bytes", ocl::resource::MessagePackValue::makeUnsigned(package.targetMaxThreadgroupLocalMemoryBytes) },
    { "uses_threadgroup_local_cache", ocl::resource::MessagePackValue::makeBool(package.usesThreadgroupLocalCache) }
  });
}

std::optional<std::int32_t> parseCanonicalInt32(std::string_view value) {
  if(value.empty()) {
    return std::nullopt;
  }
  std::string text(value);
  char* end = nullptr;
  const long parsed = std::strtol(text.c_str(), &end, 10);
  if(end == nullptr || *end != '\0') {
    return std::nullopt;
  }
  if(parsed < std::numeric_limits<std::int32_t>::min() ||
     parsed > std::numeric_limits<std::int32_t>::max()) {
    return std::nullopt;
  }
  return static_cast<std::int32_t>(parsed);
}

PrismMetalThreadgroupPlan planPrismMetalThreadgroup(
  const PrismSpatialPassSchedule& pass,
  const PrismSpatialMetalTargetContract& target
) {
  PrismMetalThreadgroupPlan plan;
  plan.width = target.defaultThreadgroupWidth;
  plan.height = target.defaultThreadgroupHeight;
  plan.usesLocalCache =
    (pass.axis == "x" && pass.localCache.find("halo_x") != std::string::npos) ||
    (pass.axis == "y" && pass.localCache.find("halo_y") != std::string::npos);
  if(!plan.usesLocalCache) {
    return plan;
  }

  const auto radius = static_cast<std::uint32_t>(std::max(pass.radius, 0));
  auto cacheWidth = pass.axis == "x" ? plan.width + radius * 2 : plan.width;
  auto cacheHeight = pass.axis == "y" ? plan.height + radius * 2 : plan.height;
  plan.localMemoryBytes = cacheWidth * cacheHeight * target.pixelStorageBytes;
  while(pass.axis == "x" && plan.height > 1 && plan.localMemoryBytes > target.maxThreadgroupLocalMemoryBytes) {
    plan.height /= 2;
    cacheHeight = plan.height;
    plan.localMemoryBytes = cacheWidth * cacheHeight * target.pixelStorageBytes;
  }
  while(pass.axis == "y" && plan.width > 1 && plan.localMemoryBytes > target.maxThreadgroupLocalMemoryBytes) {
    plan.width /= 2;
    cacheWidth = plan.width;
    plan.localMemoryBytes = cacheWidth * cacheHeight * target.pixelStorageBytes;
  }
  return plan;
}

Diagnostic makeError(std::string code, std::string message) {
  return { DiagnosticSeverity::error, std::move(code), std::move(message), 0 };
}

const FunctionDecl* findFunction(const Module& module, const std::string& name) {
  const auto found = std::find_if(module.functions.begin(), module.functions.end(), [&](const auto& function) {
    return function.name == name;
  });
  return found == module.functions.end() ? nullptr : &*found;
}

const StructDecl* findStruct(const Module& module, const std::string& name) {
  const auto found = std::find_if(module.structs.begin(), module.structs.end(), [&](const auto& type) {
    return type.name == name;
  });
  return found == module.structs.end() ? nullptr : &*found;
}

const ContextDecl* findContext(const Module& module, const std::string& name) {
  const auto found = std::find_if(module.contexts.begin(), module.contexts.end(), [&](const auto& context) {
    return context.name == name;
  });
  return found == module.contexts.end() ? nullptr : &*found;
}

bool hasStructField(const StructDecl& type, const std::string& field) {
  return std::any_of(type.fields.begin(), type.fields.end(), [&](const auto& candidate) {
    return candidate.name == field;
  });
}

Diagnostic makeError(std::string code, std::string message);

const FunctionDecl* findFunction(const Module& module, const std::string& name);

std::optional<double> moduleConstantScalar(
  const Module& module,
  std::size_t expressionIndex,
  std::unordered_set<std::size_t>& activeExpressions
) {
  if(expressionIndex >= module.expressions.size() || !activeExpressions.insert(expressionIndex).second) {
    return std::nullopt;
  }
  const Expression& expression = module.expressions[expressionIndex];
  std::optional<double> result;
  if(expression.kind == ExpressionKind::literal && expression.type.spelling == "number") {
    try {
      result = std::stod(expression.canonical);
    } catch(const std::exception&) {
      result = std::nullopt;
    }
  } else if(expression.kind == ExpressionKind::value) {
    const auto found = std::find_if(module.constants.begin(), module.constants.end(), [&](const auto& constant) {
      return constant.name == expression.name;
    });
    if(found != module.constants.end()) {
      result = moduleConstantScalar(module, found->expression, activeExpressions);
    }
  } else if(expression.kind == ExpressionKind::unary && expression.name == "-" &&
            expression.children.size() == 1) {
    const auto value = moduleConstantScalar(module, expression.children[0], activeExpressions);
    result = value ? std::optional<double>(-*value) : std::nullopt;
  } else if(expression.kind == ExpressionKind::binary && expression.children.size() == 2) {
    const auto left = moduleConstantScalar(module, expression.children[0], activeExpressions);
    const auto right = moduleConstantScalar(module, expression.children[1], activeExpressions);
    if(left && right) {
      if(expression.name == "+") {
        result = *left + *right;
      } else if(expression.name == "-") {
        result = *left - *right;
      } else if(expression.name == "*") {
        result = *left * *right;
      } else if(expression.name == "/" && *right != 0.0) {
        result = *left / *right;
      }
    }
  }
  activeExpressions.erase(expressionIndex);
  return result;
}

std::optional<double> moduleConstantScalar(const Module& module, std::size_t expressionIndex) {
  std::unordered_set<std::size_t> activeExpressions;
  return moduleConstantScalar(module, expressionIndex, activeExpressions);
}

bool isZeroScalar(const Module& module, std::size_t expressionIndex) {
  const auto value = moduleConstantScalar(module, expressionIndex);
  return value && *value == 0.0;
}

bool isOneScalar(const Module& module, std::size_t expressionIndex) {
  const auto value = moduleConstantScalar(module, expressionIndex);
  return value && *value == 1.0;
}

const Binding* findBinding(const FunctionDecl& function, const std::string& name) {
  const auto found = std::find_if(function.bindings.begin(), function.bindings.end(), [&](const auto& binding) {
    return binding.name == name;
  });
  return found == function.bindings.end() ? nullptr : &*found;
}

class BoundedRangeAnalyzer {
public:
  explicit BoundedRangeAnalyzer(const Module& module) : module_(module) {}

  [[nodiscard]] bool provesFunctionOutputBounded(
    const FunctionDecl& function,
    std::unordered_set<std::string> boundedInputs = {}
  ) {
    if(!function.returnExpression) {
      return false;
    }
    return provesFunctionOutputBounded(function.name, *function.returnExpression, function, std::move(boundedInputs));
  }

private:
  [[nodiscard]] bool provesFunctionOutputBounded(
    const std::string& functionName,
    std::size_t returnExpression,
    const FunctionDecl& function,
    std::unordered_set<std::string> boundedInputs = {}
  ) {
    if(!activeFunctions_.insert(functionName).second) {
      return false;
    }
    const auto previous = boundedValuesByFunction_.find(functionName);
    const bool hadPrevious = previous != boundedValuesByFunction_.end();
    const std::unordered_set<std::string> previousValues = hadPrevious
      ? previous->second
      : std::unordered_set<std::string>{};
    if(!boundedInputs.empty()) {
      boundedValuesByFunction_[functionName] = std::move(boundedInputs);
    } else {
      boundedValuesByFunction_.erase(functionName);
    }
    const bool bounded = provesExpressionBounded(returnExpression, &function);
    if(hadPrevious) {
      boundedValuesByFunction_[functionName] = previousValues;
    } else {
      boundedValuesByFunction_.erase(functionName);
    }
    activeFunctions_.erase(functionName);
    return bounded;
  }

  [[nodiscard]] bool provesExpressionBounded(
    std::size_t expressionIndex,
    const FunctionDecl* functionScope
  ) {
    if(expressionIndex >= module_.expressions.size() ||
       !activeExpressions_.insert(expressionIndex).second) {
      return false;
    }
    const Expression& expression = module_.expressions[expressionIndex];
    const bool bounded = provesExpressionBoundedCore(expression, functionScope);
    activeExpressions_.erase(expressionIndex);
    return bounded;
  }

  [[nodiscard]] bool provesExpressionBoundedCore(
    const Expression& expression,
    const FunctionDecl* functionScope
  ) {
    if(expression.type.spelling != "number" &&
       expression.type.spelling != "rgb" &&
       expression.type.spelling != "vec3") {
      return false;
    }
    switch(expression.kind) {
      case ExpressionKind::literal: {
        const auto value = moduleConstantScalar(module_, indexOf(expression));
        return value && *value >= 0.0 && *value <= 1.0;
      }
      case ExpressionKind::value:
        return provesValueBounded(expression, functionScope);
      case ExpressionKind::field:
        return expression.children.size() == 1 &&
          provesExpressionBounded(expression.children[0], functionScope);
      case ExpressionKind::call:
        return provesCallBounded(expression, functionScope);
      case ExpressionKind::unary:
        return expression.name == "-" ? false :
          expression.children.size() == 1 &&
          provesExpressionBounded(expression.children[0], functionScope);
      case ExpressionKind::binary:
        return expression.name == "*" &&
          expression.children.size() == 2 &&
          provesExpressionBounded(expression.children[0], functionScope) &&
          provesExpressionBounded(expression.children[1], functionScope);
      case ExpressionKind::conditional:
        return expression.children.size() == 3 &&
          provesExpressionBounded(expression.children[1], functionScope) &&
          provesExpressionBounded(expression.children[2], functionScope);
    }
    return false;
  }

  [[nodiscard]] std::size_t indexOf(const Expression& expression) const {
    return static_cast<std::size_t>(&expression - module_.expressions.data());
  }

  [[nodiscard]] bool provesValueBounded(
    const Expression& expression,
    const FunctionDecl* functionScope
  ) {
    if(functionScope != nullptr) {
      const auto boundedValues = boundedValuesByFunction_.find(functionScope->name);
      if(boundedValues != boundedValuesByFunction_.end() &&
         boundedValues->second.find(expression.name) != boundedValues->second.end()) {
        return true;
      }
      if(const Binding* binding = findBinding(*functionScope, expression.name); binding != nullptr) {
        return provesExpressionBounded(binding->expression, functionScope);
      }
    }
    const auto constant = std::find_if(module_.constants.begin(), module_.constants.end(), [&](const auto& candidate) {
      return candidate.name == expression.name;
    });
    return constant != module_.constants.end() &&
      provesExpressionBounded(constant->expression, functionScope);
  }

  [[nodiscard]] bool provesCallBounded(
    const Expression& expression,
    const FunctionDecl* functionScope
  ) {
    if(expression.name == "clamp" && expression.children.size() == 3) {
      return isZeroScalar(module_, expression.children[1]) &&
        isOneScalar(module_, expression.children[2]);
    }
    if((expression.name == "rgb" || expression.name == "vec3") && expression.children.size() == 3) {
      return provesExpressionBounded(expression.children[0], functionScope) &&
        provesExpressionBounded(expression.children[1], functionScope) &&
        provesExpressionBounded(expression.children[2], functionScope);
    }
    if(expression.name == "select" && expression.children.size() == 3) {
      return provesExpressionBounded(expression.children[1], functionScope) &&
        provesExpressionBounded(expression.children[2], functionScope);
    }
    if((expression.name == "min" || expression.name == "max") &&
       (expression.children.size() == 1 || expression.children.size() == 2)) {
      return std::all_of(expression.children.begin(), expression.children.end(), [&](std::size_t child) {
        return provesExpressionBounded(child, functionScope);
      });
    }
    if((expression.name == "abs" || expression.name == "sqrt") &&
       expression.children.size() == 1) {
      return provesExpressionBounded(expression.children[0], functionScope);
    }
    if(expression.name == "smoothstep" && expression.children.size() == 3) {
      return true;
    }
    const FunctionDecl* function = findFunction(module_, expression.name);
    if(function == nullptr || !function->returnExpression ||
       function->parameters.size() != expression.children.size()) {
      return false;
    }
    std::unordered_set<std::string> boundedInputs;
    for(std::size_t index = 0; index < expression.children.size(); ++index) {
      if(provesExpressionBounded(expression.children[index], functionScope)) {
        boundedInputs.insert(function->parameters[index].name);
      }
    }
    return provesFunctionOutputBounded(
      function->name,
      *function->returnExpression,
      *function,
      std::move(boundedInputs)
    );
  }

  const Module& module_;
  std::unordered_set<std::string> activeFunctions_;
  std::unordered_map<std::string, std::unordered_set<std::string>> boundedValuesByFunction_;
  std::unordered_set<std::size_t> activeExpressions_;
};

std::optional<std::string> singleRequirementValue(
  const std::vector<RequirementDecl>& requirements,
  std::string_view name,
  std::vector<Diagnostic>& diagnostics
) {
  const RequirementDecl* found = nullptr;
  for(const auto& requirement : requirements) {
    if(requirement.name != name) {
      continue;
    }
    if(found != nullptr) {
      diagnostics.push_back(makeError(
        "phos.contract.requirement",
        "duplicate Phos requirement '" + std::string(name) + "'"
      ));
      return std::nullopt;
    }
    found = &requirement;
  }
  if(found == nullptr) {
    diagnostics.push_back(makeError(
      "phos.contract.requirement",
      "missing Phos requirement '" + std::string(name) + "'"
    ));
    return std::nullopt;
  }
  if(found->values.size() != 1) {
    diagnostics.push_back(makeError(
      "phos.contract.requirement",
      "Phos requirement '" + std::string(name) + "' must have one value"
    ));
    return std::nullopt;
  }
  return found->values[0];
}

std::optional<std::string> optionalSingleRequirementValue(
  const std::vector<RequirementDecl>& requirements,
  std::string_view name,
  std::vector<Diagnostic>& diagnostics
) {
  const RequirementDecl* found = nullptr;
  for(const auto& requirement : requirements) {
    if(requirement.name != name) {
      continue;
    }
    if(found != nullptr) {
      diagnostics.push_back(makeError(
        "phos.contract.requirement",
        "duplicate Phos requirement '" + std::string(name) + "'"
      ));
      return std::nullopt;
    }
    found = &requirement;
  }
  if(found == nullptr) {
    return std::nullopt;
  }
  if(found->values.size() != 1) {
    diagnostics.push_back(makeError(
      "phos.contract.requirement",
      "Phos requirement '" + std::string(name) + "' must have one value"
    ));
    return std::nullopt;
  }
  return found->values[0];
}

bool supportedTransfer(const std::string& value) {
  return value == "encoded" || value == "linear";
}

bool supportedRange(const std::string& value) {
  return value == "bounded" || value == "extended";
}

bool supportedMethodModel(const std::string& value) {
  return value == "rgb" || value == "xyz" || value == "lab" || value == "cmyk";
}

bool validInstanceName(std::string_view name) {
  if(name.empty()) {
    return false;
  }
  if(!std::isalpha(static_cast<unsigned char>(name.front())) && name.front() != '_') {
    return false;
  }
  return std::all_of(name.begin(), name.end(), [](char ch) {
    const auto c = static_cast<unsigned char>(ch);
    return std::isalnum(c) || ch == '_' || ch == '-' || ch == '.';
  });
}

std::string qualifiedPhosName(std::string_view instanceName, const std::string& name) {
  constexpr std::string_view prefix = "phos.";
  const std::string instancePrefix = "phos.instance." + std::string(instanceName) + ".";
  if(name.substr(0, prefix.size()) == prefix) {
    return instancePrefix + name.substr(prefix.size());
  }
  return instancePrefix + name;
}

std::string canonicalNumber(double value) {
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
  return out.str();
}

std::vector<ColorProgramLoweringOptions::ContextNumber> sortedContextNumbers(
  std::vector<ColorProgramLoweringOptions::ContextNumber> values
) {
  std::sort(values.begin(), values.end(), [](const auto& left, const auto& right) {
    if(left.context != right.context) {
      return left.context < right.context;
    }
    return left.field < right.field;
  });
  return values;
}

std::string linkedMethodIdentity(
  const Module& module,
  const FunctionDecl& function,
  std::string_view entryFunction
) {
  const auto typedMethod = describeTypedMethod(module, entryFunction);
  if(typedMethod.ok()) {
    return typedMethod.method.methodIdentity;
  }
  const auto preimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.phos.typed-method-identity.v0") },
    { "module_identity", ocl::resource::MessagePackValue::makeString(module.identity) },
    { "source_identity", ocl::resource::MessagePackValue::makeString(module.sourceIdentity) },
    { "method_name", ocl::resource::MessagePackValue::makeString(std::string(entryFunction)) },
    { "input_type", ocl::resource::MessagePackValue::makeString(
      function.parameters.empty() ? std::string{} : function.parameters.front().type.spelling
    ) },
    { "output_type", ocl::resource::MessagePackValue::makeString(function.returnType.spelling) },
    { "canonical_body", ocl::resource::MessagePackValue::makeString(function.canonicalBody) },
    { "uncontracted", ocl::resource::MessagePackValue::makeBool(true) }
  });
  return phosCborDigestIdentity("pht", preimage);
}

void qualifyLoweringForInstance(ColorProgramLoweringResult& lowering, std::string_view instanceName) {
  for(auto& parameter : lowering.program.parameters) {
    parameter.name = qualifiedPhosName(instanceName, parameter.name);
  }
  for(auto& resource : lowering.program.resources) {
    resource.label = qualifiedPhosName(instanceName, resource.label);
  }
  for(auto& operation : lowering.program.operations) {
    operation.label = qualifiedPhosName(instanceName, operation.label);
  }
  for(auto& entry : lowering.debugMap) {
    entry.instanceName = std::string(instanceName);
  }
}

void offsetLinkedParameterRef(
  coloragent::ColorProgramParameterRef& ref,
  std::uint32_t offset
) {
  ref.index += offset;
}

void offsetLinkedTripletParameterRefs(
  coloragent::ColorProgramTripletParameterRefs& refs,
  std::uint32_t offset
) {
  for(auto& ref : refs.values) {
    offsetLinkedParameterRef(ref, offset);
  }
}

void offsetLinkedTripletValueRef(
  coloragent::ColorProgramTripletValueRef& ref,
  std::uint32_t offset
) {
  if(ref.location == coloragent::ColorProgramTripletLocation::scratch) {
    ref.index += offset;
  }
}

void offsetLinkedOperationRefs(
  coloragent::ColorProgramOperation& operation,
  std::uint32_t parameterOffset,
  std::uint32_t resourceOffset,
  std::uint32_t scratchOffset
) {
  offsetLinkedTripletValueRef(operation.source, scratchOffset);
  offsetLinkedTripletValueRef(operation.destination, scratchOffset);
  offsetLinkedParameterRef(operation.scalarParameter, parameterOffset);
  offsetLinkedTripletParameterRefs(operation.componentAffine.scale, parameterOffset);
  offsetLinkedTripletParameterRefs(operation.componentAffine.offset, parameterOffset);
  offsetLinkedTripletParameterRefs(operation.componentClamp.minimum, parameterOffset);
  offsetLinkedTripletParameterRefs(operation.componentClamp.maximum, parameterOffset);
  offsetLinkedTripletParameterRefs(operation.componentPower.exponent, parameterOffset);
  offsetLinkedTripletParameterRefs(operation.componentMix.target, parameterOffset);
  offsetLinkedTripletParameterRefs(operation.componentMix.amount, parameterOffset);
  offsetLinkedTripletParameterRefs(operation.componentSmoothstep.edge0, parameterOffset);
  offsetLinkedTripletParameterRefs(operation.componentSmoothstep.edge1, parameterOffset);
  offsetLinkedTripletParameterRefs(operation.componentGreaterEqual.threshold, parameterOffset);
  offsetLinkedTripletParameterRefs(operation.componentSelect.falseValue, parameterOffset);
  offsetLinkedTripletParameterRefs(operation.componentSelect.trueValue, parameterOffset);
  offsetLinkedTripletValueRef(operation.componentBinary.right, scratchOffset);
  offsetLinkedTripletValueRef(operation.componentMultiplyAdd.right, scratchOffset);
  offsetLinkedTripletValueRef(operation.componentMultiplyAdd.addend, scratchOffset);
  offsetLinkedTripletValueRef(operation.componentScaleAround.center, scratchOffset);
  offsetLinkedTripletValueRef(operation.componentScaleAround.factor, scratchOffset);
  offsetLinkedTripletValueRef(operation.componentConstruct.second, scratchOffset);
  offsetLinkedTripletValueRef(operation.componentConstruct.third, scratchOffset);
  offsetLinkedTripletValueRef(operation.componentSelectValue.falseValue, scratchOffset);
  offsetLinkedTripletValueRef(operation.componentSelectValue.trueValue, scratchOffset);
  operation.resourceIndex += resourceOffset;
}

void appendLowering(
  ColorProgramLoweringResult& destination,
  ColorProgramLoweringResult source
) {
  const auto parameterOffset =
    static_cast<std::uint32_t>(destination.program.parameters.size());
  const auto resourceOffset =
    static_cast<std::uint32_t>(destination.program.resources.size());
  const auto scratchOffset = destination.program.scratchTripletCount;

  destination.program.scratchTripletCount += source.program.scratchTripletCount;
  destination.program.parameters.insert(
    destination.program.parameters.end(),
    source.program.parameters.begin(),
    source.program.parameters.end()
  );
  destination.parameters.values.insert(
    destination.parameters.values.end(),
    source.parameters.values.begin(),
    source.parameters.values.end()
  );
  destination.program.resources.insert(
    destination.program.resources.end(),
    source.program.resources.begin(),
    source.program.resources.end()
  );
  for(auto& operation : source.program.operations) {
    offsetLinkedOperationRefs(operation, parameterOffset, resourceOffset, scratchOffset);
    destination.program.operations.push_back(std::move(operation));
  }
  for(auto& entry : source.debugMap) {
    offsetLinkedTripletValueRef(entry.value, scratchOffset);
    destination.debugMap.push_back(std::move(entry));
  }
  destination.program.outputDomain = source.program.outputDomain;
  destination.program.outputValueKind = source.program.outputValueKind;
}

} // namespace

PrismSpatialProgramResult lowerPrismToSpatialProgram(const PrismModule& module) {
  PrismSpatialProgramResult result;
  if(module.identity.empty()) {
    result.diagnostics.push_back(makeError(
      "phos.prism.spatial.module-identity",
      "PRISM spatial lowering requires a compiled module identity"
    ));
  }
  if(module.instrumentName.empty()) {
    result.diagnostics.push_back(makeError(
      "phos.prism.spatial.instrument",
      "PRISM spatial lowering requires an instrument declaration"
    ));
  }

  std::unordered_set<std::string> resourceNames;
  std::unordered_set<std::string> writableResources;
  for(const auto& port : module.ports) {
    if(!resourceNames.insert(port.name).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.resource",
        "duplicate PRISM resource '" + port.name + "'"
      ));
    }
    if(port.name == "output") {
      writableResources.insert(port.name);
    }
    const auto kind = port.name == "output"
      ? PrismProgramResourceKind::output
      : PrismProgramResourceKind::input;
    result.program.resources.push_back({
      kind,
      port.name,
      port.type,
      port.transfer,
      port.range,
      {}
    });
  }
  for(const auto& temporary : module.temporaries) {
    if(!resourceNames.insert(temporary.name).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.resource",
        "duplicate PRISM resource '" + temporary.name + "'"
      ));
    }
    writableResources.insert(temporary.name);
    result.program.resources.push_back({
      PrismProgramResourceKind::temporary,
      temporary.name,
      temporary.type,
      {},
      {},
      temporary.lifetime
    });
  }
  if(resourceNames.find("input") == resourceNames.end()) {
    result.diagnostics.push_back(makeError(
      "phos.prism.spatial.input",
      "PRISM spatial program requires an input port"
    ));
  }
  if(resourceNames.find("output") == resourceNames.end()) {
    result.diagnostics.push_back(makeError(
      "phos.prism.spatial.output",
      "PRISM spatial program requires an output port"
    ));
  }

  std::unordered_set<std::string> constantNames;
  std::unordered_map<std::string, std::string> constantValues;
  for(const auto& constant : module.constants) {
    if(!constantNames.insert(constant.name).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.constant",
        "duplicate PRISM topology constant '" + constant.name + "'"
      ));
    }
    constantValues[constant.name] = constant.canonicalValue;
    result.program.topologyConstants.push_back(constant);
  }

  std::unordered_set<std::string> parameterNames;
  for(const auto& parameter : module.parameters) {
    if(!parameterNames.insert(parameter.name).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.parameter",
        "duplicate PRISM parameter '" + parameter.name + "'"
      ));
    }
    result.program.parameters.push_back({
      parameter.name,
      parameter.type,
      parameter.canonicalDefault,
      parameter.canonicalMin,
      parameter.canonicalMax
    });
  }

  std::unordered_set<std::string> stencilNames;
  for(const auto& stencil : module.stencils) {
    if(!stencilNames.insert(stencil.name).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.stencil",
        "duplicate PRISM stencil '" + stencil.name + "'"
      ));
    }
    if(stencil.sourceType.spelling != "image<rgb<f32>>" ||
       stencil.coordType.spelling != "pixel_coord" ||
       stencil.axisType.spelling != "axis2" ||
       stencil.returnType.spelling != "rgb<f32>") {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.stencil",
        "PRISM stencil '" + stencil.name + "' has an unsupported v0 signature"
      ));
    }
    if(stencil.radiusConstant.empty() ||
       !constantNames.contains(stencil.radiusConstant) ||
       stencil.offsetVariable.empty() ||
       stencil.weightFunction.empty() ||
       !stencil.readsSource ||
       !stencil.normalizes) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.stencil",
        "PRISM stencil '" + stencil.name + "' is not a normalized bounded source stencil"
      ));
    }
    result.program.stencils.push_back({
      stencil.name,
      stencil.sourceParameter,
      stencil.sourceType,
      stencil.coordParameter,
      stencil.coordType,
      stencil.axisParameter,
      stencil.axisType,
      stencil.returnType,
      stencil.offsetVariable,
      stencil.radiusConstant,
      stencil.weightFunction,
      stencil.weightParameter,
      stencil.readsSource,
      stencil.normalizes
    });
  }

  std::unordered_set<std::string> helperNames;
  for(const auto& helper : module.helperFunctions) {
    if(!helperNames.insert(helper.name).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.helper",
        "duplicate PRISM helper function '" + helper.name + "'"
      ));
    }
    const bool supportedGaussian =
      helper.kind == "gaussian_exp_squared" &&
      helper.offsetType.spelling == "i32" &&
      helper.sigmaType.spelling == "f32" &&
      helper.returnType.spelling == "f32" &&
      !helper.epsilonConstant.empty();
    const bool supportedConstant =
      helper.kind == "constant_one" &&
      helper.offsetType.spelling == "i32" &&
      helper.sigmaParameter.empty() &&
      helper.returnType.spelling == "f32";
    if(!supportedGaussian && !supportedConstant) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.helper",
        "PRISM helper function '" + helper.name + "' has an unsupported v0 contract"
      ));
    }
    result.program.helperFunctions.push_back({
      helper.name,
      helper.kind,
      helper.offsetParameter,
      helper.offsetType,
      helper.sigmaParameter,
      helper.sigmaType,
      helper.returnType,
      constantValues.contains(helper.epsilonConstant) ? constantValues[helper.epsilonConstant] : helper.epsilonConstant
    });
  }

  std::unordered_set<std::string> entryNames;
  for(const auto& entry : module.entries) {
    if(!entryNames.insert(entry.name).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.entry",
        "duplicate PRISM entry '" + entry.name + "'"
      ));
    }
  }

  std::uint32_t passIndex = 0;
  for(const auto& pass : module.passes) {
    if(entryNames.find(pass.name) == entryNames.end()) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.entry",
        "PRISM pass '" + pass.name + "' has no matching entry"
      ));
    }
    if(resourceNames.find(pass.input) == resourceNames.end()) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.input",
        "PRISM pass '" + pass.name + "' input '" + pass.input + "' is undeclared"
      ));
    }
    if(writableResources.find(pass.output) == writableResources.end()) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.output",
        "PRISM pass '" + pass.name + "' output '" + pass.output + "' is not writable"
      ));
    }
    if(constantNames.find(pass.radius) == constantNames.end()) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.radius",
        "PRISM pass '" + pass.name + "' radius '" + pass.radius + "' is not a topology constant"
      ));
    }
    const auto stencil = std::find_if(module.stencils.begin(), module.stencils.end(), [&](const auto& candidate) {
      return candidate.name == pass.stencilFunction;
    });
    if(stencil == module.stencils.end()) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.stencil",
        "PRISM pass '" + pass.name + "' stencil '" + pass.stencilFunction + "' is undeclared"
      ));
    } else if(stencil->radiusConstant != pass.radius) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.stencil-radius",
        "PRISM pass '" + pass.name + "' radius '" + pass.radius +
          "' does not match stencil radius '" + stencil->radiusConstant + "'"
      ));
    } else if(!helperNames.contains(stencil->weightFunction)) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.stencil-weight",
        "PRISM pass '" + pass.name + "' stencil weight function '" + stencil->weightFunction + "' is undeclared"
      ));
    } else if(!stencil->weightParameter.empty() && !parameterNames.contains(stencil->weightParameter)) {
      result.diagnostics.push_back(makeError(
        "phos.prism.spatial.stencil-weight",
        "PRISM pass '" + pass.name + "' stencil weight parameter '" + stencil->weightParameter + "' is undeclared"
      ));
    }
    result.program.passes.push_back({
      passIndex++,
      pass.name,
      pass.kind,
      pass.name,
      pass.axis,
      pass.input,
      pass.output,
      pass.stencilFunction,
      pass.radius,
      pass.border,
      pass.readExtent,
      pass.threadgroup,
      pass.localCache
    });
  }

  if(!result.diagnostics.empty()) {
    return result;
  }

  result.program.moduleIdentity = module.identity;
  result.program.sourceIdentity = module.sourceIdentity;
  result.program.moduleName = module.name;
  result.program.moduleVersion = module.version;
  result.program.instrumentName = module.instrumentName;

  std::vector<ocl::resource::MessagePackValue> parameterSnapshotValues;
  parameterSnapshotValues.reserve(result.program.parameters.size());
  for(const auto& parameter : result.program.parameters) {
    parameterSnapshotValues.push_back(ocl::resource::MessagePackValue::makeMap({
      { "name", ocl::resource::MessagePackValue::makeString(parameter.name) },
      { "type", ocl::resource::MessagePackValue::makeString(parameter.type.spelling) },
      { "value", makeCanonicalNumberValue(parameter.canonicalDefault) }
    }));
  }
  const auto parameterSnapshotPreimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.phos.prism-parameter-snapshot.v0") },
    { "module_identity", ocl::resource::MessagePackValue::makeString(module.identity) },
    { "values", ocl::resource::MessagePackValue::makeArray(std::move(parameterSnapshotValues)) }
  });
  result.program.parameterSnapshotIdentity = phosCborDigestIdentity("pps", parameterSnapshotPreimage);

  std::vector<ocl::resource::MessagePackValue> constants;
  constants.reserve(result.program.topologyConstants.size());
  for(const auto& constant : result.program.topologyConstants) {
    constants.push_back(makePrismConstantIdentityValue(constant));
  }
  std::vector<ocl::resource::MessagePackValue> parameters;
  parameters.reserve(module.parameters.size());
  for(const auto& parameter : module.parameters) {
    parameters.push_back(makePrismParameterIdentityValue(parameter));
  }
  std::vector<ocl::resource::MessagePackValue> resources;
  resources.reserve(result.program.resources.size());
  for(const auto& resource : result.program.resources) {
    resources.push_back(makePrismResourceIdentityValue(resource));
  }
  std::vector<ocl::resource::MessagePackValue> stencils;
  stencils.reserve(result.program.stencils.size());
  for(const auto& stencil : result.program.stencils) {
    stencils.push_back(makePrismStencilIdentityValue(stencil));
  }
  std::vector<ocl::resource::MessagePackValue> helpers;
  helpers.reserve(result.program.helperFunctions.size());
  for(const auto& helper : result.program.helperFunctions) {
    helpers.push_back(makePrismHelperFunctionIdentityValue(helper));
  }
  std::vector<ocl::resource::MessagePackValue> passes;
  passes.reserve(result.program.passes.size());
  for(const auto& pass : result.program.passes) {
    passes.push_back(makePrismPassIdentityValue(pass));
  }
  const auto programPreimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.phos.prism-spatial-program.v0") },
    { "module_identity", ocl::resource::MessagePackValue::makeString(module.identity) },
    { "source_identity", ocl::resource::MessagePackValue::makeString(module.sourceIdentity) },
    { "module_name", ocl::resource::MessagePackValue::makeString(module.name) },
    { "module_version", ocl::resource::MessagePackValue::makeUnsigned(module.version) },
    { "instrument", ocl::resource::MessagePackValue::makeString(module.instrumentName) },
    { "topology_constants", ocl::resource::MessagePackValue::makeArray(std::move(constants)) },
    { "parameter_layout", ocl::resource::MessagePackValue::makeArray(std::move(parameters)) },
    { "resources", ocl::resource::MessagePackValue::makeArray(std::move(resources)) },
    { "stencils", ocl::resource::MessagePackValue::makeArray(std::move(stencils)) },
    { "helper_functions", ocl::resource::MessagePackValue::makeArray(std::move(helpers)) },
    { "passes", ocl::resource::MessagePackValue::makeArray(std::move(passes)) }
  });
  result.program.identity = phosCborDigestIdentity("psp", programPreimage);
  result.program.identityInput =
    "deterministic-cbor:opencolorlab.phos.prism-spatial-program.v0:" + result.program.identity;
  return result;
}

PrismSpatialExecutablePlanResult preparePrismSpatialExecutablePlan(
  const PrismSpatialProgram& program
) {
  PrismSpatialExecutablePlanResult result;
  if(program.identity.empty()) {
    result.diagnostics.push_back(makeError(
      "phos.prism.executable.spatial-program",
      "PRISM executable planning requires a spatial program identity"
    ));
  }
  if(program.parameterSnapshotIdentity.empty()) {
    result.diagnostics.push_back(makeError(
      "phos.prism.executable.parameters",
      "PRISM executable planning requires a parameter snapshot identity"
    ));
  }

  std::unordered_map<std::string, std::uint32_t> resourceSlots;
  bool hasInput = false;
  bool hasOutput = false;
  std::uint32_t slot = 0;
  for(const auto& resource : program.resources) {
    if(resource.name.empty()) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.resource",
        "PRISM executable resource has no name"
      ));
      continue;
    }
    if(!resourceSlots.emplace(resource.name, slot).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.resource",
        "duplicate PRISM executable resource '" + resource.name + "'"
      ));
    }
    if(resource.kind == PrismProgramResourceKind::input && resource.name == "input") {
      hasInput = true;
    }
    if(resource.kind == PrismProgramResourceKind::output && resource.name == "output") {
      hasOutput = true;
    }
    result.plan.resources.push_back({
      slot++,
      resource.kind,
      resource.name,
      resource.type,
      resource.transfer,
      resource.range,
      resource.lifetime
    });
  }
  if(!hasInput) {
    result.diagnostics.push_back(makeError(
      "phos.prism.executable.input",
      "PRISM executable plan requires an input image resource"
    ));
  }
  if(!hasOutput) {
    result.diagnostics.push_back(makeError(
      "phos.prism.executable.output",
      "PRISM executable plan requires an output image resource"
    ));
  }

  std::unordered_map<std::string, std::int32_t> integerConstants;
  for(const auto& constant : program.topologyConstants) {
    if(constant.type.spelling != "i32") {
      continue;
    }
    const auto parsed = parseCanonicalInt32(constant.canonicalValue);
    if(!parsed) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.constant",
        "PRISM topology constant '" + constant.name + "' is not a canonical i32"
      ));
      continue;
    }
    integerConstants[constant.name] = *parsed;
  }

  std::unordered_map<std::string, PrismProgramStencil> stencils;
  for(const auto& stencil : program.stencils) {
    if(!stencils.emplace(stencil.name, stencil).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.stencil",
        "duplicate PRISM executable stencil '" + stencil.name + "'"
      ));
    }
    result.plan.stencils.push_back(stencil);
  }

  std::unordered_map<std::string, PrismProgramHelperFunction> helpers;
  for(const auto& helper : program.helperFunctions) {
    if(!helpers.emplace(helper.name, helper).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.helper",
        "duplicate PRISM executable helper '" + helper.name + "'"
      ));
    }
    result.plan.helperFunctions.push_back(helper);
  }

  std::unordered_map<std::string, std::uint32_t> parameterSlots;
  for(std::uint32_t index = 0; index < program.parameters.size(); ++index) {
    parameterSlots[program.parameters[index].name] = index;
  }

  std::unordered_set<std::uint32_t> seenPassIndexes;
  for(const auto& pass : program.passes) {
    if(!seenPassIndexes.insert(pass.index).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.pass-index",
        "duplicate PRISM pass index " + std::to_string(pass.index)
      ));
    }
    if(pass.kind != "separable_stencil") {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.pass-kind",
        "PRISM pass '" + pass.name + "' uses unsupported pass kind '" + pass.kind + "'"
      ));
    }
    const auto inputSlot = resourceSlots.find(pass.inputResource);
    if(inputSlot == resourceSlots.end()) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.input",
        "PRISM pass '" + pass.name + "' input '" + pass.inputResource + "' is undeclared"
      ));
      continue;
    }
    const auto outputSlot = resourceSlots.find(pass.outputResource);
    if(outputSlot == resourceSlots.end()) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.output",
        "PRISM pass '" + pass.name + "' output '" + pass.outputResource + "' is undeclared"
      ));
      continue;
    }
    const auto outputResource = std::find_if(program.resources.begin(), program.resources.end(), [&](const auto& resource) {
      return resource.name == pass.outputResource;
    });
    if(outputResource == program.resources.end() || outputResource->kind == PrismProgramResourceKind::input) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.output",
        "PRISM pass '" + pass.name + "' output '" + pass.outputResource + "' is not writable"
      ));
    }
    const auto radius = integerConstants.find(pass.radiusConstant);
    if(radius == integerConstants.end()) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.radius",
        "PRISM pass '" + pass.name + "' radius '" + pass.radiusConstant + "' is not an i32 topology constant"
      ));
      continue;
    }
    if(radius->second < 0) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.radius",
        "PRISM pass '" + pass.name + "' radius must be non-negative"
      ));
    }
    if(pass.border != "clamp_to_edge") {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.border",
        "PRISM pass '" + pass.name + "' uses unsupported border policy '" + pass.border + "'"
      ));
    }
    const auto stencil = stencils.find(pass.stencilFunction);
    if(stencil == stencils.end()) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.stencil",
        "PRISM pass '" + pass.name + "' stencil '" + pass.stencilFunction + "' is undeclared"
      ));
    } else if(stencil->second.radiusConstant != pass.radiusConstant) {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.stencil-radius",
        "PRISM pass '" + pass.name + "' radius '" + pass.radiusConstant +
          "' does not match stencil radius '" + stencil->second.radiusConstant + "'"
      ));
    } else {
      if(!helpers.contains(stencil->second.weightFunction)) {
        result.diagnostics.push_back(makeError(
          "phos.prism.executable.stencil-weight",
          "PRISM pass '" + pass.name + "' stencil weight function '" +
            stencil->second.weightFunction + "' is undeclared"
        ));
      }
      if(!stencil->second.weightParameter.empty() && !parameterSlots.contains(stencil->second.weightParameter)) {
        result.diagnostics.push_back(makeError(
          "phos.prism.executable.stencil-weight",
          "PRISM pass '" + pass.name + "' stencil weight parameter '" +
            stencil->second.weightParameter + "' is undeclared"
        ));
      }
    }

    PrismSpatialPassSchedule scheduled;
    scheduled.index = pass.index;
    scheduled.name = pass.name;
    scheduled.kind = pass.kind;
    scheduled.entry = pass.entry;
    scheduled.inputSlot = inputSlot->second;
    scheduled.outputSlot = outputSlot->second;
    scheduled.axis = pass.axis;
    scheduled.stencilFunction = pass.stencilFunction;
    scheduled.radiusConstant = pass.radiusConstant;
    scheduled.radius = radius->second;
    scheduled.border = pass.border;
    scheduled.threadgroup = pass.threadgroup;
    scheduled.localCache = pass.localCache;

    if(pass.axis == "x") {
      scheduled.haloLeft = radius->second;
      scheduled.haloRight = radius->second;
      const std::string expectedReadExtent =
        "x[-" + pass.radiusConstant + ".." + pass.radiusConstant + "],y[0..0]";
      if(pass.readExtent != expectedReadExtent) {
        result.diagnostics.push_back(makeError(
          "phos.prism.executable.read-extent",
          "PRISM x-axis pass '" + pass.name + "' read extent does not match its radius constant"
        ));
      }
      if(pass.threadgroup != "line_tile_x") {
        result.diagnostics.push_back(makeError(
          "phos.prism.executable.threadgroup",
          "PRISM x-axis pass '" + pass.name + "' must use line_tile_x"
        ));
      }
    } else if(pass.axis == "y") {
      scheduled.haloTop = radius->second;
      scheduled.haloBottom = radius->second;
      const std::string expectedReadExtent =
        "x[0..0],y[-" + pass.radiusConstant + ".." + pass.radiusConstant + "]";
      if(pass.readExtent != expectedReadExtent) {
        result.diagnostics.push_back(makeError(
          "phos.prism.executable.read-extent",
          "PRISM y-axis pass '" + pass.name + "' read extent does not match its radius constant"
        ));
      }
      if(pass.threadgroup != "line_tile_y") {
        result.diagnostics.push_back(makeError(
          "phos.prism.executable.threadgroup",
          "PRISM y-axis pass '" + pass.name + "' must use line_tile_y"
        ));
      }
    } else {
      result.diagnostics.push_back(makeError(
        "phos.prism.executable.axis",
        "PRISM pass '" + pass.name + "' uses unsupported axis '" + pass.axis + "'"
      ));
    }
    if(stencil != stencils.end() &&
       helpers.contains(stencil->second.weightFunction) &&
       (stencil->second.weightParameter.empty() || parameterSlots.contains(stencil->second.weightParameter))) {
      result.plan.passBindings.push_back({
        pass.index,
        pass.stencilFunction,
        stencil->second.weightFunction,
        stencil->second.weightParameter,
        !stencil->second.weightParameter.empty(),
        stencil->second.weightParameter.empty() ? 0 : parameterSlots.at(stencil->second.weightParameter),
        inputSlot->second,
        outputSlot->second,
        pass.radiusConstant,
        radius->second
      });
    }
    result.plan.passes.push_back(std::move(scheduled));
  }

  if(result.plan.passes.size() != program.passes.size()) {
    result.diagnostics.push_back(makeError(
      "phos.prism.executable.pass-count",
      "PRISM executable plan could not schedule every spatial pass"
    ));
  }
  std::sort(result.plan.passes.begin(), result.plan.passes.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.index < rhs.index;
  });

  if(!result.diagnostics.empty()) {
    return result;
  }

  result.plan.spatialProgramIdentity = program.identity;
  result.plan.parameterSnapshotIdentity = program.parameterSnapshotIdentity;
  result.plan.parameters = program.parameters;

  std::vector<ocl::resource::MessagePackValue> parameters;
  parameters.reserve(result.plan.parameters.size());
  for(const auto& parameter : result.plan.parameters) {
    parameters.push_back(makePrismProgramParameterIdentityValue(parameter));
  }
  std::vector<ocl::resource::MessagePackValue> resources;
  resources.reserve(result.plan.resources.size());
  for(const auto& resource : result.plan.resources) {
    resources.push_back(makePrismResourceSlotIdentityValue(resource));
  }
  std::vector<ocl::resource::MessagePackValue> stencilsForIdentity;
  stencilsForIdentity.reserve(result.plan.stencils.size());
  for(const auto& stencil : result.plan.stencils) {
    stencilsForIdentity.push_back(makePrismStencilIdentityValue(stencil));
  }
  std::vector<ocl::resource::MessagePackValue> helpersForIdentity;
  helpersForIdentity.reserve(result.plan.helperFunctions.size());
  for(const auto& helper : result.plan.helperFunctions) {
    helpersForIdentity.push_back(makePrismHelperFunctionIdentityValue(helper));
  }
  std::vector<ocl::resource::MessagePackValue> passes;
  passes.reserve(result.plan.passes.size());
  for(const auto& pass : result.plan.passes) {
    passes.push_back(makePrismPassScheduleIdentityValue(pass));
  }
  std::vector<ocl::resource::MessagePackValue> passBindings;
  passBindings.reserve(result.plan.passBindings.size());
  for(const auto& binding : result.plan.passBindings) {
    passBindings.push_back(makePrismPassBindingIdentityValue(binding));
  }
  const auto preimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.phos.prism-spatial-executable-plan.v0") },
    { "spatial_program_identity", ocl::resource::MessagePackValue::makeString(program.identity) },
    { "parameter_snapshot_identity", ocl::resource::MessagePackValue::makeString(program.parameterSnapshotIdentity) },
    { "parameter_layout", ocl::resource::MessagePackValue::makeArray(std::move(parameters)) },
    { "resources", ocl::resource::MessagePackValue::makeArray(std::move(resources)) },
    { "stencils", ocl::resource::MessagePackValue::makeArray(std::move(stencilsForIdentity)) },
    { "helper_functions", ocl::resource::MessagePackValue::makeArray(std::move(helpersForIdentity)) },
    { "pass_bindings", ocl::resource::MessagePackValue::makeArray(std::move(passBindings)) },
    { "passes", ocl::resource::MessagePackValue::makeArray(std::move(passes)) }
  });
  result.plan.identity = phosCborDigestIdentity("psx", preimage);
  result.plan.identityInput =
    "deterministic-cbor:opencolorlab.phos.prism-spatial-executable-plan.v0:" + result.plan.identity;
  return result;
}

std::string prismMetalIdentifier(std::string_view value) {
  std::string out;
  out.reserve(value.size());
  for(const char c : value) {
    const auto byte = static_cast<unsigned char>(c);
    out.push_back(std::isalnum(byte) || c == '_' ? c : '_');
  }
  if(out.empty() || std::isdigit(static_cast<unsigned char>(out.front()))) {
    out.insert(out.begin(), '_');
  }
  return out;
}

std::string prismMetalFunctionName(const PrismSpatialPassSchedule& pass) {
  return "phos_prism_" + prismMetalIdentifier(pass.name) + "_pass_" + std::to_string(pass.index);
}

const PrismSpatialPassBinding* findPrismPassBinding(
  const PrismSpatialExecutablePlan& plan,
  std::uint32_t passIndex
) {
  const auto found = std::find_if(plan.passBindings.begin(), plan.passBindings.end(), [&](const auto& binding) {
    return binding.passIndex == passIndex;
  });
  return found == plan.passBindings.end() ? nullptr : &*found;
}

PrismSpatialMetalTargetContract identifyPrismSpatialMetalTargetContract(
  PrismSpatialMetalTargetContract target
) {
  PrismSpatialMetalTargetContract identityTarget = target;
  identityTarget.identity.clear();
  target.identity = phosCborDigestIdentity("pmt", makePrismMetalTargetContractValue(identityTarget));
  target.identityInput =
    "deterministic-cbor:opencolorlab.phos.prism-metal-target-contract.v0:" + target.identity;
  return target;
}

PrismSpatialMetalTargetContract defaultPrismSpatialMetalTargetContract() {
  PrismSpatialMetalTargetContract target;
  target.maxThreadgroupLocalMemoryBytes = kPrismMetalDefaultMaxThreadgroupLocalMemoryBytes;
  target.defaultThreadgroupWidth = kPrismMetalDefaultThreadgroupWidth;
  target.defaultThreadgroupHeight = kPrismMetalDefaultThreadgroupHeight;
  target.pixelStorageBytes = kPrismMetalFloat4Bytes;
  return identifyPrismSpatialMetalTargetContract(std::move(target));
}

PrismSpatialMetalSourceResult generatePrismSpatialMetalSource(
  const PrismSpatialExecutablePlan& plan
) {
  return generatePrismSpatialMetalSource(plan, defaultPrismSpatialMetalTargetContract());
}

PrismSpatialMetalSourceResult generatePrismSpatialMetalSource(
  const PrismSpatialExecutablePlan& plan,
  const PrismSpatialMetalTargetContract& target
) {
  PrismSpatialMetalSourceResult result;
  result.program.executablePlanIdentity = plan.identity;
  result.program.targetContractIdentity = target.identity;
  result.program.targetMaxThreadgroupLocalMemoryBytes = target.maxThreadgroupLocalMemoryBytes;
  result.program.backend = target.backend;
  if(plan.identity.empty()) {
    result.diagnostics.push_back(makeError(
      "phos.prism.metal.executable-plan",
      "PRISM Metal source generation requires an executable plan identity"
    ));
  }
  if(target.identity.empty()) {
    result.diagnostics.push_back(makeError(
      "phos.prism.metal.target-contract",
      "PRISM Metal source generation requires a target contract identity"
    ));
  }
  if(target.backend != result.program.backend) {
    result.diagnostics.push_back(makeError(
      "phos.prism.metal.target-backend",
      "PRISM Metal target contract backend mismatch"
    ));
  }
  if(target.defaultThreadgroupWidth == 0 || target.defaultThreadgroupHeight == 0) {
    result.diagnostics.push_back(makeError(
      "phos.prism.metal.threadgroup-shape",
      "PRISM Metal target contract requires non-zero default threadgroup dimensions"
    ));
  }
  if(target.pixelStorageBytes == 0) {
    result.diagnostics.push_back(makeError(
      "phos.prism.metal.pixel-storage",
      "PRISM Metal target contract requires non-zero pixel storage size"
    ));
  }
  if(target.maxThreadgroupLocalMemoryBytes == 0) {
    result.diagnostics.push_back(makeError(
      "phos.prism.metal.threadgroup-local-memory",
      "PRISM Metal target contract requires non-zero threadgroup local-memory budget"
    ));
  }
  if(plan.resources.empty()) {
    result.diagnostics.push_back(makeError(
      "phos.prism.metal.resources",
      "PRISM Metal source generation requires resource slots"
    ));
  }
  if(plan.passes.empty()) {
    result.diagnostics.push_back(makeError(
      "phos.prism.metal.passes",
      "PRISM Metal source generation requires scheduled passes"
    ));
  }
  if(plan.stencils.empty()) {
    result.diagnostics.push_back(makeError(
      "phos.prism.metal.stencils",
      "PRISM Metal source generation requires stencil contracts"
    ));
  }

  for(const auto& resource : plan.resources) {
    if(resource.type.spelling != "image<rgb<f32>>") {
      result.diagnostics.push_back(makeError(
        "phos.prism.metal.resource-type",
        "PRISM Metal source generation currently supports only image<rgb<f32>> resources"
      ));
    }
  }

  std::unordered_map<std::string, PrismProgramStencil> stencils;
  for(const auto& stencil : plan.stencils) {
    if(!stencils.emplace(stencil.name, stencil).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.metal.stencil",
        "duplicate PRISM Metal stencil contract '" + stencil.name + "'"
      ));
    }
  }

  std::unordered_map<std::string, PrismProgramHelperFunction> helpers;
  for(const auto& helper : plan.helperFunctions) {
    if(!helpers.emplace(helper.name, helper).second) {
      result.diagnostics.push_back(makeError(
        "phos.prism.metal.helper",
        "duplicate PRISM Metal helper contract '" + helper.name + "'"
      ));
    }
    const bool supportedGaussian =
      helper.kind == "gaussian_exp_squared" &&
      helper.offsetType.spelling == "i32" &&
      helper.sigmaType.spelling == "f32" &&
      helper.returnType.spelling == "f32" &&
      !helper.epsilonConstant.empty();
    const bool supportedConstant =
      helper.kind == "constant_one" &&
      helper.offsetType.spelling == "i32" &&
      helper.sigmaParameter.empty() &&
      helper.returnType.spelling == "f32";
    if(!supportedGaussian && !supportedConstant) {
      result.diagnostics.push_back(makeError(
        "phos.prism.metal.helper-contract",
        "PRISM Metal helper '" + helper.name + "' has an unsupported v0 contract"
      ));
    }
  }

  for(const auto& pass : plan.passes) {
    if(pass.kind != "separable_stencil") {
      result.diagnostics.push_back(makeError(
        "phos.prism.metal.pass-kind",
        "PRISM Metal source generation supports only separable_stencil passes"
      ));
    }
    if(pass.axis != "x" && pass.axis != "y") {
      result.diagnostics.push_back(makeError(
        "phos.prism.metal.axis",
        "PRISM Metal source generation supports only x and y pass axes"
      ));
    }
    if(pass.inputSlot >= plan.resources.size() || pass.outputSlot >= plan.resources.size()) {
      result.diagnostics.push_back(makeError(
        "phos.prism.metal.resource-slot",
        "PRISM Metal pass '" + pass.name + "' references a resource slot outside the plan"
      ));
    }
    if(pass.radius < 0) {
      result.diagnostics.push_back(makeError(
        "phos.prism.metal.radius",
        "PRISM Metal pass '" + pass.name + "' has a negative radius"
      ));
    }
    if(pass.border != "clamp_to_edge") {
      result.diagnostics.push_back(makeError(
        "phos.prism.metal.border",
        "PRISM Metal source generation currently supports only clamp_to_edge borders"
      ));
    }
    const auto stencil = stencils.find(pass.stencilFunction);
    if(stencil == stencils.end()) {
      result.diagnostics.push_back(makeError(
        "phos.prism.metal.stencil",
        "PRISM Metal pass '" + pass.name + "' stencil '" + pass.stencilFunction + "' is undeclared"
      ));
    } else {
      const auto& contract = stencil->second;
      if(contract.sourceType.spelling != "image<rgb<f32>>" ||
         contract.coordType.spelling != "pixel_coord" ||
         contract.axisType.spelling != "axis2" ||
         contract.returnType.spelling != "rgb<f32>" ||
         contract.radiusConstant != pass.radiusConstant ||
         contract.offsetVariable != "offset" ||
         !contract.readsSource ||
         !contract.normalizes) {
        result.diagnostics.push_back(makeError(
          "phos.prism.metal.stencil-contract",
          "PRISM Metal pass '" + pass.name + "' has an unsupported stencil contract"
        ));
      }
      if(!helpers.contains(contract.weightFunction)) {
        result.diagnostics.push_back(makeError(
          "phos.prism.metal.stencil-contract",
          "PRISM Metal pass '" + pass.name + "' stencil weight function '" +
            contract.weightFunction + "' is undeclared"
        ));
      }
    }
    const auto* binding = findPrismPassBinding(plan, pass.index);
    if(binding == nullptr) {
      result.diagnostics.push_back(makeError(
        "phos.prism.metal.binding",
        "PRISM Metal pass '" + pass.name + "' has no prepared binding"
      ));
    } else {
      if(binding->stencilFunction != pass.stencilFunction ||
         binding->inputSlot != pass.inputSlot ||
         binding->outputSlot != pass.outputSlot ||
         binding->radiusConstant != pass.radiusConstant ||
         binding->radius != pass.radius) {
        result.diagnostics.push_back(makeError(
          "phos.prism.metal.binding",
          "PRISM Metal pass '" + pass.name + "' binding does not match schedule"
        ));
      }
      if(binding->hasWeightParameter &&
         (binding->weightParameterSlot >= plan.parameters.size() ||
          plan.parameters[binding->weightParameterSlot].name != binding->weightParameter ||
          plan.parameters[binding->weightParameterSlot].type.spelling != "f32")) {
        result.diagnostics.push_back(makeError(
          "phos.prism.metal.parameter",
          "PRISM Metal pass '" + pass.name + "' binding references an invalid weight parameter slot"
        ));
      }
      if(!helpers.contains(binding->helperFunction)) {
        result.diagnostics.push_back(makeError(
          "phos.prism.metal.helper",
          "PRISM Metal pass '" + pass.name + "' binding references undeclared helper '" +
            binding->helperFunction + "'"
        ));
      }
    }
    const auto threadgroupPlan = planPrismMetalThreadgroup(pass, target);
    if(threadgroupPlan.usesLocalCache &&
       threadgroupPlan.localMemoryBytes > target.maxThreadgroupLocalMemoryBytes) {
      result.diagnostics.push_back(makeError(
        "phos.prism.metal.threadgroup-local-memory",
        "PRISM Metal pass '" + pass.name + "' exceeds target threadgroup local-memory limit"
      ));
    }
  }

  if(!result.diagnostics.empty()) {
    return result;
  }

  std::ostringstream source;
  source << "#include <metal_stdlib>\n";
  source << "using namespace metal;\n\n";
  source << "struct PrismSpatialUniforms {\n";
  source << "    uint width;\n";
  source << "    uint height;\n";
  source << "    uint4 dispatch_rect;\n";
  source << "};\n\n";
  for(const auto& helper : plan.helperFunctions) {
    source << "static float prism_helper_" << prismMetalIdentifier(helper.name)
      << "(int " << prismMetalIdentifier(helper.offsetParameter);
    if(helper.kind == "gaussian_exp_squared") {
      source << ", float " << prismMetalIdentifier(helper.sigmaParameter);
    }
    source << ") {\n";
    if(helper.kind == "gaussian_exp_squared") {
      source << "    float x = float(" << prismMetalIdentifier(helper.offsetParameter) << ");\n";
      source << "    float s = max(" << prismMetalIdentifier(helper.sigmaParameter)
        << ", " << helper.epsilonConstant << "f);\n";
      source << "    return exp(-(x * x) / (2.0f * s * s));\n";
    } else {
      source << "    (void)" << prismMetalIdentifier(helper.offsetParameter) << ";\n";
      source << "    return 1.0f;\n";
    }
    source << "}\n\n";
  }

  std::vector<PrismSpatialMetalFunction> functions;
  functions.reserve(plan.passes.size());
  bool usesThreadgroupLocalCache = false;
  for(const auto& pass : plan.passes) {
    const auto threadgroupPlan = planPrismMetalThreadgroup(pass, target);
    const auto functionName = prismMetalFunctionName(pass);
    functions.push_back({
      pass.index,
      pass.name,
      pass.axis,
      functionName,
      pass.stencilFunction,
      pass.inputSlot,
      pass.outputSlot,
      pass.radius,
      threadgroupPlan.width,
      threadgroupPlan.height,
      threadgroupPlan.localMemoryBytes,
      threadgroupPlan.usesLocalCache
    });
    source << "kernel void " << functionName << "(\n";
    for(std::uint32_t resourceIndex = 0; resourceIndex < plan.resources.size(); ++resourceIndex) {
      source << "    device float4* resource" << resourceIndex << " [[buffer(" << resourceIndex << ")]],\n";
    }
    source << "    device const float* parameters [[buffer(" << plan.resources.size() << ")]],\n";
    source << "    constant PrismSpatialUniforms& uniforms [[buffer(" << plan.resources.size() + 1 << ")]],\n";
    source << "    uint2 gid [[thread_position_in_grid]],\n";
    source << "    uint2 tid [[thread_position_in_threadgroup]],\n";
    source << "    uint2 group_id [[threadgroup_position_in_grid]]) {\n";
    if(threadgroupPlan.usesLocalCache) {
      usesThreadgroupLocalCache = true;
      source << "    constexpr uint prism_tile_width = " << threadgroupPlan.width << ";\n";
      source << "    constexpr uint prism_tile_height = " << threadgroupPlan.height << ";\n";
      source << "    constexpr uint prism_radius = " << pass.radius << ";\n";
      if(pass.axis == "x") {
        source << "    constexpr uint prism_cache_width = prism_tile_width + prism_radius * 2;\n";
        source << "    constexpr uint prism_cache_height = prism_tile_height;\n";
      } else {
        source << "    constexpr uint prism_cache_width = prism_tile_width;\n";
        source << "    constexpr uint prism_cache_height = prism_tile_height + prism_radius * 2;\n";
      }
      source << "    threadgroup float4 prism_cache[prism_cache_height * prism_cache_width];\n";
      source << "    uint group_origin_x = uniforms.dispatch_rect.x + group_id.x * prism_tile_width;\n";
      source << "    uint group_origin_y = uniforms.dispatch_rect.y + group_id.y * prism_tile_height;\n";
      if(pass.axis == "x") {
        source << "    for (uint cache_x = tid.x; cache_x < prism_cache_width; cache_x += prism_tile_width) {\n";
        source << "        int source_x_i = int(group_origin_x + cache_x) - int(prism_radius);\n";
        source << "        uint source_x = uint(clamp(source_x_i, 0, int(uniforms.width) - 1));\n";
        source << "        uint source_y = uint(clamp(int(group_origin_y + tid.y), 0, int(uniforms.height) - 1));\n";
        source << "        prism_cache[tid.y * prism_cache_width + cache_x] = resource" << pass.inputSlot << "[source_y * uniforms.width + source_x];\n";
        source << "    }\n";
      } else {
        source << "    for (uint cache_y = tid.y; cache_y < prism_cache_height; cache_y += prism_tile_height) {\n";
        source << "        uint source_x = uint(clamp(int(group_origin_x + tid.x), 0, int(uniforms.width) - 1));\n";
        source << "        int source_y_i = int(group_origin_y + cache_y) - int(prism_radius);\n";
        source << "        uint source_y = uint(clamp(source_y_i, 0, int(uniforms.height) - 1));\n";
        source << "        prism_cache[cache_y * prism_cache_width + tid.x] = resource" << pass.inputSlot << "[source_y * uniforms.width + source_x];\n";
        source << "    }\n";
      }
      source << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    }
    source << "    uint rect_x = uniforms.dispatch_rect.x;\n";
    source << "    uint rect_y = uniforms.dispatch_rect.y;\n";
    source << "    uint rect_width = uniforms.dispatch_rect.z;\n";
    source << "    uint rect_height = uniforms.dispatch_rect.w;\n";
    source << "    if (gid.x >= rect_width || gid.y >= rect_height) {\n";
    source << "        return;\n";
    source << "    }\n";
    source << "    uint pixel_x = rect_x + gid.x;\n";
    source << "    uint pixel_y = rect_y + gid.y;\n";
    source << "    if (pixel_x >= uniforms.width || pixel_y >= uniforms.height) {\n";
    source << "        return;\n";
    source << "    }\n";
    source << "    uint pixel_index = pixel_y * uniforms.width + pixel_x;\n";
    const auto& binding = *findPrismPassBinding(plan, pass.index);
    const auto& helper = helpers.at(binding.helperFunction);
    if(binding.hasWeightParameter) {
      source << "    float prism_weight_parameter = parameters[" << binding.weightParameterSlot << "];\n";
    } else {
      source << "    (void)parameters;\n";
    }
    source << "    float3 weighted = float3(0.0f);\n";
    source << "    float normalizer = 0.0f;\n";
    source << "    for (int offset = -" << pass.radius << "; offset <= " << pass.radius << "; ++offset) {\n";
    if(threadgroupPlan.usesLocalCache) {
      if(pass.axis == "x") {
        source << "        uint cache_x = uint(int(tid.x) + int(prism_radius) + offset);\n";
        source << "        float4 sample = prism_cache[tid.y * prism_cache_width + cache_x];\n";
      } else {
        source << "        uint cache_y = uint(int(tid.y) + int(prism_radius) + offset);\n";
        source << "        float4 sample = prism_cache[cache_y * prism_cache_width + tid.x];\n";
      }
    } else {
      if(pass.axis == "x") {
        source << "        uint sample_x = uint(clamp(int(pixel_x) + offset, 0, int(uniforms.width) - 1));\n";
        source << "        uint sample_y = pixel_y;\n";
      } else {
        source << "        uint sample_x = pixel_x;\n";
        source << "        uint sample_y = uint(clamp(int(pixel_y) + offset, 0, int(uniforms.height) - 1));\n";
      }
      source << "        float4 sample = resource" << pass.inputSlot << "[sample_y * uniforms.width + sample_x];\n";
    }
    source << "        float weight = prism_helper_" << prismMetalIdentifier(helper.name)
      << "(offset";
    if(binding.hasWeightParameter) {
      source << ", prism_weight_parameter";
    }
    source << ");\n";
    source << "        weighted += sample.xyz * weight;\n";
    source << "        normalizer += weight;\n";
    source << "    }\n";
    source << "    resource" << pass.outputSlot << "[pixel_index] = float4(weighted / normalizer, 0.0f);\n";
    source << "}\n\n";
  }

  result.program.functions = std::move(functions);
  result.program.source = source.str();
  result.program.sourceByteLength = result.program.source.size();
  result.program.usesThreadgroupLocalCache = usesThreadgroupLocalCache;
  const auto* sourceBytes = reinterpret_cast<const std::uint8_t*>(result.program.source.data());
  result.program.sourceIdentity = digest::blake3PrefixedBase58b12(
    "pms",
    std::span<const std::uint8_t>(sourceBytes, result.program.source.size())
  );

  std::vector<ocl::resource::MessagePackValue> functionValues;
  functionValues.reserve(result.program.functions.size());
  for(const auto& function : result.program.functions) {
    functionValues.push_back(makePrismMetalFunctionIdentityValue(function));
  }
  const auto preimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.phos.prism-metal-source.v0") },
    { "backend", ocl::resource::MessagePackValue::makeString(result.program.backend) },
    { "executable_plan_identity", ocl::resource::MessagePackValue::makeString(plan.identity) },
    { "target_contract_identity", ocl::resource::MessagePackValue::makeString(target.identity) },
    { "source_identity", ocl::resource::MessagePackValue::makeString(result.program.sourceIdentity) },
    { "source_byte_length", ocl::resource::MessagePackValue::makeUnsigned(result.program.sourceByteLength) },
    { "functions", ocl::resource::MessagePackValue::makeArray(std::move(functionValues)) },
    { "target_max_threadgroup_local_memory_bytes", ocl::resource::MessagePackValue::makeUnsigned(result.program.targetMaxThreadgroupLocalMemoryBytes) },
    { "uses_threadgroup_local_cache", ocl::resource::MessagePackValue::makeBool(result.program.usesThreadgroupLocalCache) }
  });
  result.program.identity = phosCborDigestIdentity("pmg", preimage);
  result.program.identityInput =
    "deterministic-cbor:opencolorlab.phos.prism-metal-source.v0:" + result.program.identity;
  return result;
}

PrismSpatialMetalPackage packagePrismSpatialMetalSource(
  const PrismSpatialExecutablePlan& plan,
  const PrismSpatialMetalSource& source
) {
  PrismSpatialMetalPackage package;
  package.backend = source.backend;
  package.executablePlanIdentity = plan.identity;
  package.targetContractIdentity = source.targetContractIdentity;
  package.generatedProgramIdentity = source.identity;
  package.sourceIdentity = source.sourceIdentity;
  package.sourceBytes.assign(source.source.begin(), source.source.end());
  package.resources = plan.resources;
  package.resourceBufferCount = static_cast<std::uint32_t>(plan.resources.size());
  package.parameterBufferIndex = static_cast<std::uint32_t>(plan.resources.size());
  package.uniformsBufferIndex = static_cast<std::uint32_t>(plan.resources.size() + 1);
  package.targetMaxThreadgroupLocalMemoryBytes = source.targetMaxThreadgroupLocalMemoryBytes;
  package.usesThreadgroupLocalCache = source.usesThreadgroupLocalCache;
  package.functions = source.functions;
  PrismSpatialMetalPackage identityPackage = package;
  identityPackage.identity.clear();
  package.identity = phosCborDigestIdentity("pmp", makePrismMetalPackageValue(identityPackage));
  package.identityInput =
    "deterministic-cbor:opencolorlab.phos.prism-metal-package.v0:" + package.identity;
  return package;
}

std::vector<std::uint8_t> encodePrismSpatialMetalPackageCbor(
  const PrismSpatialMetalPackage& package
) {
  return ocl::resource::encodeDeterministicCbor(makePrismMetalPackageValue(package));
}

MethodContractResult inspectMethodContract(
  const Module& module,
  std::string_view entryFunction
) {
  MethodContractResult result;
  const FunctionDecl* function = findFunction(module, std::string(entryFunction));
  if(function == nullptr) {
    result.diagnostics.push_back(makeError(
      "phos.contract.entry",
      "entry function '" + std::string(entryFunction) + "' was not found"
    ));
    return result;
  }
  if(function->parameters.size() != 1 ||
     !supportedMethodModel(function->parameters[0].type.spelling) ||
     !supportedMethodModel(function->returnType.spelling)) {
    result.diagnostics.push_back(makeError(
      "phos.contract.entry-signature",
      "entry function '" + std::string(entryFunction) +
        "' must be one colour-model input to one colour-model output"
    ));
    return result;
  }

  result.contract.inputModel =
    optionalSingleRequirementValue(function->requirements, "input.model", result.diagnostics)
      .value_or(function->parameters[0].type.spelling);
  result.contract.outputModel =
    optionalSingleRequirementValue(function->requirements, "output.model", result.diagnostics)
      .value_or(function->returnType.spelling);
  const auto inputTransfer =
    singleRequirementValue(function->requirements, "input.transfer", result.diagnostics);
  const auto inputRange =
    singleRequirementValue(function->requirements, "input.range", result.diagnostics);
  const auto outputTransfer =
    singleRequirementValue(function->requirements, "output.transfer", result.diagnostics);
  const auto outputRange =
    singleRequirementValue(function->requirements, "output.range", result.diagnostics);
  if(inputTransfer) {
    result.contract.inputTransfer = *inputTransfer;
  }
  if(inputRange) {
    result.contract.inputRange = *inputRange;
  }
  if(outputTransfer) {
    result.contract.outputTransfer = *outputTransfer;
  }
  if(outputRange) {
    result.contract.outputRange = *outputRange;
  }
  if(!result.diagnostics.empty()) {
    return result;
  }

  if(!supportedMethodModel(result.contract.inputModel)) {
    result.diagnostics.push_back(makeError(
      "phos.contract.model",
      "unsupported Phos input model contract '" + result.contract.inputModel + "'"
    ));
  }
  if(!supportedMethodModel(result.contract.outputModel)) {
    result.diagnostics.push_back(makeError(
      "phos.contract.model",
      "unsupported Phos output model contract '" + result.contract.outputModel + "'"
    ));
  }
  if(result.contract.inputModel != function->parameters[0].type.spelling) {
    result.diagnostics.push_back(makeError(
      "phos.contract.model",
      "input.model '" + result.contract.inputModel +
        "' does not match entry input type '" + function->parameters[0].type.spelling + "'"
    ));
  }
  if(result.contract.outputModel != function->returnType.spelling) {
    result.diagnostics.push_back(makeError(
      "phos.contract.model",
      "output.model '" + result.contract.outputModel +
        "' does not match entry output type '" + function->returnType.spelling + "'"
    ));
  }
  if(!supportedTransfer(result.contract.inputTransfer)) {
    result.diagnostics.push_back(makeError(
      "phos.contract.transfer",
      "unsupported Phos input transfer contract '" + result.contract.inputTransfer + "'"
    ));
  }
  if(!supportedTransfer(result.contract.outputTransfer)) {
    result.diagnostics.push_back(makeError(
      "phos.contract.transfer",
      "unsupported Phos output transfer contract '" + result.contract.outputTransfer + "'"
    ));
  }
  if(result.contract.inputTransfer != result.contract.outputTransfer) {
    result.diagnostics.push_back(makeError(
      "phos.contract.transfer",
      "Phos v0 requires matching input/output transfer contracts"
    ));
  }
  if(!supportedRange(result.contract.inputRange)) {
    result.diagnostics.push_back(makeError(
      "phos.contract.range",
      "unsupported Phos input range contract '" + result.contract.inputRange + "'"
    ));
  }
  if(!supportedRange(result.contract.outputRange)) {
    result.diagnostics.push_back(makeError(
      "phos.contract.range",
      "unsupported Phos output range contract '" + result.contract.outputRange + "'"
    ));
  }
  if(!result.diagnostics.empty()) {
    return result;
  }

  if(result.contract.outputRange == "bounded") {
    BoundedRangeAnalyzer analyzer(module);
    std::unordered_set<std::string> boundedInputs;
    if(result.contract.inputRange == "bounded") {
      boundedInputs.insert(function->parameters[0].name);
    }
    result.contract.outputRangeBoundedProven =
      analyzer.provesFunctionOutputBounded(*function, std::move(boundedInputs));
    if(!result.contract.outputRangeBoundedProven) {
      result.diagnostics.push_back(makeError(
        "phos.contract.output-range",
        "output.range bounded is not proven by entry function '" + std::string(entryFunction) + "'"
      ));
    }
  }
  return result;
}

TypedMethodResult describeTypedMethod(
  const Module& module,
  std::string_view entryFunction
) {
  TypedMethodResult result;
  const FunctionDecl* function = findFunction(module, std::string(entryFunction));
  if(function == nullptr) {
    result.diagnostics.push_back(makeError(
      "phos.method.entry",
      "entry function '" + std::string(entryFunction) + "' was not found"
    ));
    return result;
  }
  if(function->parameters.size() != 1) {
    result.diagnostics.push_back(makeError(
      "phos.method.signature",
      "typed Phos method requires exactly one input parameter"
    ));
    return result;
  }

  auto contract = inspectMethodContract(module, entryFunction);
  if(!contract.ok()) {
    result.diagnostics = std::move(contract.diagnostics);
    return result;
  }

  result.method.moduleIdentity = module.identity;
  result.method.sourceIdentity = module.sourceIdentity;
  result.method.moduleName = module.name;
  result.method.moduleVersion = module.version;
  result.method.methodName = std::string(entryFunction);
  result.method.inputType = function->parameters.front().type;
  result.method.outputType = function->returnType;
  result.method.contract = std::move(contract.contract);
  result.method.parameters = module.parameters;
  result.method.contexts = module.contexts;
  result.method.dependencies = function->dependencies;

  const auto expressionPreimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.phos.typed-expression-identity.v0") },
    { "module_identity", ocl::resource::MessagePackValue::makeString(module.identity) },
    { "method_name", ocl::resource::MessagePackValue::makeString(std::string(entryFunction)) },
    { "canonical_body", ocl::resource::MessagePackValue::makeString(function->canonicalBody) },
    { "dependencies", ocl::resource::MessagePackValue::makeArray(
      makeDependencyIdentityValues(function->dependencies)
    ) }
  });
  result.method.typedExpressionIdentity = phosCborDigestIdentity("pte", expressionPreimage);

  std::ostringstream identityInput;
  identityInput << "deterministic-cbor:opencolorlab.phos.typed-method-identity.v0"
    << ":module=" << module.identity
    << ":source=" << module.sourceIdentity
    << ":name=" << module.name
    << ":version=" << module.version
    << ":method=" << entryFunction
    << ":input=" << result.method.inputType.spelling
    << ":output=" << result.method.outputType.spelling
    << ":contract=" << result.method.contract.inputModel
    << "," << result.method.contract.inputTransfer
    << "," << result.method.contract.inputRange
    << "->" << result.method.contract.outputModel
    << "," << result.method.contract.outputTransfer
    << "," << result.method.contract.outputRange
    << ":bounded=" << (result.method.contract.outputRangeBoundedProven ? "1" : "0")
    << ":typed-expression=" << result.method.typedExpressionIdentity;
  for(const auto& parameter : result.method.parameters) {
    identityInput << ";parameter=" << parameter.name
      << ":" << parameter.type.spelling
      << ":default=" << parameter.canonicalDefault;
    if(parameter.canonicalMin && parameter.canonicalMax) {
      identityInput << ":range=" << *parameter.canonicalMin << ".." << *parameter.canonicalMax;
    }
  }
  for(const auto& context : result.method.contexts) {
    identityInput << ";context=" << context.name << ":" << context.type.spelling;
  }
  for(const auto& dependency : result.method.dependencies) {
    identityInput << ";dependency=" << static_cast<std::uint32_t>(dependency.kind)
      << ":" << dependency.name
      << ":" << dependency.type.spelling;
  }
  result.method.identityInput = identityInput.str();

  std::vector<ocl::resource::MessagePackValue> parameters;
  parameters.reserve(result.method.parameters.size());
  for(const auto& parameter : result.method.parameters) {
    std::vector<std::pair<std::string, ocl::resource::MessagePackValue>> fields{
      { "name", ocl::resource::MessagePackValue::makeString(parameter.name) },
      { "type", ocl::resource::MessagePackValue::makeString(parameter.type.spelling) },
      { "default", makeCanonicalNumberValue(parameter.canonicalDefault) }
    };
    if(parameter.canonicalMin && parameter.canonicalMax) {
      fields.push_back({ "min", makeCanonicalNumberValue(*parameter.canonicalMin) });
      fields.push_back({ "max", makeCanonicalNumberValue(*parameter.canonicalMax) });
    }
    parameters.push_back(ocl::resource::MessagePackValue::makeMap(std::move(fields)));
  }
  std::vector<ocl::resource::MessagePackValue> contexts;
  contexts.reserve(result.method.contexts.size());
  for(const auto& context : result.method.contexts) {
    contexts.push_back(ocl::resource::MessagePackValue::makeMap({
      { "name", ocl::resource::MessagePackValue::makeString(context.name) },
      { "type", ocl::resource::MessagePackValue::makeString(context.type.spelling) }
    }));
  }
  const auto methodPreimage = ocl::resource::MessagePackValue::makeMap({
    { "schema", ocl::resource::MessagePackValue::makeString("opencolorlab.phos.typed-method-identity.v0") },
    { "module_identity", ocl::resource::MessagePackValue::makeString(module.identity) },
    { "source_identity", ocl::resource::MessagePackValue::makeString(module.sourceIdentity) },
    { "module_name", ocl::resource::MessagePackValue::makeString(module.name) },
    { "module_version", ocl::resource::MessagePackValue::makeUnsigned(module.version) },
    { "method_name", ocl::resource::MessagePackValue::makeString(std::string(entryFunction)) },
    { "input_type", ocl::resource::MessagePackValue::makeString(result.method.inputType.spelling) },
    { "output_type", ocl::resource::MessagePackValue::makeString(result.method.outputType.spelling) },
    { "contract", ocl::resource::MessagePackValue::makeMap({
      { "input_model", ocl::resource::MessagePackValue::makeString(result.method.contract.inputModel) },
      { "input_transfer", ocl::resource::MessagePackValue::makeString(result.method.contract.inputTransfer) },
      { "input_range", ocl::resource::MessagePackValue::makeString(result.method.contract.inputRange) },
      { "output_model", ocl::resource::MessagePackValue::makeString(result.method.contract.outputModel) },
      { "output_transfer", ocl::resource::MessagePackValue::makeString(result.method.contract.outputTransfer) },
      { "output_range", ocl::resource::MessagePackValue::makeString(result.method.contract.outputRange) },
      { "output_range_bounded_proven",
        ocl::resource::MessagePackValue::makeBool(result.method.contract.outputRangeBoundedProven) }
    }) },
    { "parameters", ocl::resource::MessagePackValue::makeArray(std::move(parameters)) },
    { "contexts", ocl::resource::MessagePackValue::makeArray(std::move(contexts)) },
    { "dependencies", ocl::resource::MessagePackValue::makeArray(
      makeDependencyIdentityValues(result.method.dependencies)
    ) },
    { "typed_expression_identity",
      ocl::resource::MessagePackValue::makeString(result.method.typedExpressionIdentity) }
  });
  result.method.methodIdentity = phosCborDigestIdentity("pht", methodPreimage);
  return result;
}

ColorProgramLoweringResult lowerToColorProgram(
  const Module& module,
  const ColorProgramLoweringOptions& options
) {
  return ColorProgramLowerer(module, options).lower();
}

bool LinkedProgramResult::ok() const {
  return diagnostics.empty();
}

bool PhosColorComputationResult::ok() const {
  return diagnostics.empty();
}

bool ExecutableProgramResult::ok() const {
  return diagnostics.empty();
}

LinkedProgramResult linkProgram(
  std::vector<LinkedProgramInvocation> invocations,
  const LinkedProgramOptions& options
) {
  LinkedProgramResult result;
  if(invocations.empty()) {
    result.diagnostics.push_back(makeError("phos.link.empty", "linked Phos program requires at least one invocation"));
    return result;
  }
  if(options.workingContextIdentity.empty()) {
    result.diagnostics.push_back(makeError(
      "phos.link.working-context",
      "linked Phos program requires one resolved working context identity"
    ));
    return result;
  }

  std::unordered_set<std::string> instances;
  std::ostringstream identityInput;
  identityInput << "phos-linked-program-v0:working-context=" << options.workingContextIdentity;
  std::ostringstream contextSnapshotInput;
  contextSnapshotInput << "phos-context-snapshot-v0";
  bool hasContextSnapshot = false;

  result.program.workingContextIdentity = options.workingContextIdentity;
  result.program.invocations = std::move(invocations);
  result.program.stages.reserve(result.program.invocations.size());

  for(const auto& invocation : result.program.invocations) {
    if(!validInstanceName(invocation.instanceName)) {
      result.diagnostics.push_back(makeError(
        "phos.link.instance",
        "invalid Phos linked-program instance name '" + invocation.instanceName + "'"
      ));
      continue;
    }
    if(!instances.insert(invocation.instanceName).second) {
      result.diagnostics.push_back(makeError(
        "phos.link.instance",
        "duplicate Phos linked-program instance name '" + invocation.instanceName + "'"
      ));
      continue;
    }
    if(invocation.module.identity.empty()) {
      result.diagnostics.push_back(makeError(
        "phos.link.module-identity",
        "module for instance '" + invocation.instanceName + "' has no identity"
      ));
      continue;
    }
    const FunctionDecl* function = findFunction(invocation.module, invocation.entryFunction);
    if(function == nullptr) {
      result.diagnostics.push_back(makeError(
        "phos.link.entry",
        "entry function '" + invocation.entryFunction + "' was not found for instance '" +
          invocation.instanceName + "'"
      ));
      continue;
    }
    if(function->parameters.size() != 1 ||
       function->parameters[0].type.spelling != function->returnType.spelling ||
       (function->parameters[0].type.spelling != "rgb" &&
        function->parameters[0].type.spelling != "xyz")) {
      result.diagnostics.push_back(makeError(
        "phos.link.entry-signature",
        "entry function for instance '" + invocation.instanceName + "' must be rgb -> rgb or xyz -> xyz in the v0 linker"
      ));
      continue;
    }
    if(function->parameters[0].type.spelling == "xyz" &&
       invocation.domain != coloragent::ColorProgramDomain::d50LinearXyz) {
      result.diagnostics.push_back(makeError(
        "phos.link.domain",
        "xyz entry function for instance '" + invocation.instanceName +
          "' requires the D50 XYZ ColorProgram domain"
      ));
      continue;
    }
    std::unordered_set<std::string> contextBindings;
    for(const auto& binding : invocation.contextNumbers) {
      if(!std::isfinite(binding.value)) {
        result.diagnostics.push_back(makeError(
          "phos.link.context-binding",
          "context binding '" + binding.context + "." + binding.field + "' for instance '" +
            invocation.instanceName + "' is not finite"
        ));
        continue;
      }
      const std::string key = binding.context + "." + binding.field;
      if(!contextBindings.insert(key).second) {
        result.diagnostics.push_back(makeError(
          "phos.link.context-binding",
          "duplicate context binding '" + key + "' for instance '" + invocation.instanceName + "'"
        ));
        continue;
      }
      const ContextDecl* context = findContext(invocation.module, binding.context);
      if(context == nullptr) {
        result.diagnostics.push_back(makeError(
          "phos.link.context-binding",
          "undeclared context '" + binding.context + "' for instance '" + invocation.instanceName + "'"
        ));
        continue;
      }
      const StructDecl* contextType = findStruct(invocation.module, context->type.spelling);
      if(contextType == nullptr || !hasStructField(*contextType, binding.field)) {
        result.diagnostics.push_back(makeError(
          "phos.link.context-binding",
          "undeclared context field '" + binding.context + "." + binding.field +
            "' for instance '" + invocation.instanceName + "'"
        ));
      }
    }
    for(const auto& context : invocation.module.contexts) {
      const StructDecl* contextType = findStruct(invocation.module, context.type.spelling);
      if(contextType == nullptr) {
        result.diagnostics.push_back(makeError(
          "phos.link.context-binding",
          "context '" + context.name + "' for instance '" + invocation.instanceName +
            "' has undeclared type '" + context.type.spelling + "'"
        ));
        continue;
      }
      for(const auto& field : contextType->fields) {
        const std::string key = context.name + "." + field.name;
        if(contextBindings.find(key) == contextBindings.end()) {
          result.diagnostics.push_back(makeError(
            "phos.link.context-binding",
            "missing context binding '" + key + "' for instance '" + invocation.instanceName + "'"
          ));
        }
      }
    }

    LinkedProgramStage stage;
    stage.instanceName = invocation.instanceName;
    stage.moduleName = invocation.module.name;
    stage.moduleVersion = invocation.module.version;
    stage.methodIdentity = linkedMethodIdentity(invocation.module, *function, invocation.entryFunction);
    stage.moduleIdentity = invocation.module.identity;
    stage.entryFunction = invocation.entryFunction;
    stage.inputType = function->parameters[0].type;
    stage.outputType = function->returnType;
    stage.dependencies = function->dependencies;

    identityInput << ";stage=" << invocation.instanceName
      << ":" << stage.methodIdentity
      << ":module=" << invocation.module.identity
      << ":" << invocation.entryFunction
      << ":domain=" << static_cast<std::uint32_t>(invocation.domain);
    for(const auto& binding : sortedContextNumbers(invocation.contextNumbers)) {
      identityInput << ":context-field=" << binding.context << "." << binding.field;
      contextSnapshotInput << ";instance=" << invocation.instanceName
        << ":context=" << binding.context
        << "." << binding.field
        << "=" << canonicalNumber(binding.value);
      hasContextSnapshot = true;
    }
    result.program.stages.push_back(std::move(stage));
  }

  if(!result.diagnostics.empty()) {
    result.program.stages.clear();
    result.program.invocations.clear();
    return result;
  }

  const std::string derivedContextSnapshotIdentity = hasContextSnapshot
    ? phosDigestIdentity("phx", contextSnapshotInput.str())
    : std::string{};
  if(!options.contextSnapshotIdentity.empty() &&
     options.contextSnapshotIdentity != derivedContextSnapshotIdentity) {
    result.diagnostics.push_back(makeError(
      "phos.link.context-snapshot-identity",
      "supplied context snapshot identity does not match bound context values"
    ));
    result.program.stages.clear();
    result.program.invocations.clear();
    return result;
  }
  result.program.contextSnapshotIdentity = derivedContextSnapshotIdentity;
  result.program.identityInput = identityInput.str();
  result.program.identity = phosDigestIdentity("phl", result.program.identityInput);
  return result;
}

ColorProgramLoweringResult lowerToColorProgram(const LinkedProgram& linkedProgram) {
  ColorProgramLoweringResult result;
  if(linkedProgram.stages.size() != linkedProgram.invocations.size()) {
    result.diagnostics.push_back(makeError(
      "phos.lower.linked-shape",
      "linked Phos program stage count does not match invocation count"
    ));
    return result;
  }
  result.program.label = "phos-linked-color-program";
  result.program.inputDomain = linkedProgram.invocations.front().domain;
  result.program.outputDomain = linkedProgram.invocations.front().domain;
  result.program.inputValueKind = coloragent::ColorProgramValueKind::colorTriplet;
  result.program.outputValueKind = coloragent::ColorProgramValueKind::colorTriplet;

  for(const auto& invocation : linkedProgram.invocations) {
    ColorProgramLoweringOptions options;
    options.entryFunction = invocation.entryFunction;
    options.domain = invocation.domain;
    options.contextNumbers = invocation.contextNumbers;
    auto lowering = lowerToColorProgram(invocation.module, options);
    if(!lowering.ok()) {
      result.diagnostics.insert(result.diagnostics.end(), lowering.diagnostics.begin(), lowering.diagnostics.end());
      return result;
    }
    if(result.program.operations.empty()) {
      result.program.inputDomain = lowering.program.inputDomain;
      result.program.outputDomain = lowering.program.inputDomain;
      result.program.inputValueKind = lowering.program.inputValueKind;
      result.program.outputValueKind = lowering.program.inputValueKind;
    }
    if(result.program.outputDomain != lowering.program.inputDomain ||
       result.program.outputValueKind != lowering.program.inputValueKind) {
      result.diagnostics.push_back(makeError(
        "phos.lower.linked-domain",
        "linked Phos invocation '" + invocation.instanceName + "' does not match previous output domain"
      ));
      return result;
    }
    qualifyLoweringForInstance(lowering, invocation.instanceName);
    appendLowering(result, std::move(lowering));
  }

  const std::string identityInput = "phos-linked-color-program:" + linkedProgram.identity;
  result.program.identityInput = identityInput;
  result.program.identity = phosDigestIdentity("cpg", identityInput);
  return result;
}

PhosColorComputationResult lowerLinkedProgramToColorComputation(
  const LinkedProgram& linkedProgram
) {
  PhosColorComputationResult result;
  const auto executable = normalizeExecutableProgram(linkedProgram);
  if(!executable.ok()) {
    result.diagnostics = executable.diagnostics;
    return result;
  }
  auto lowering = lowerToColorProgram(linkedProgram);
  if(!lowering.ok()) {
    result.diagnostics = lowering.diagnostics;
    return result;
  }

  result.computation.linkedProgramIdentity = linkedProgram.identity;
  result.computation.normalizedExecutableProgramIdentity = executable.program.identity;
  result.computation.workingContextIdentity = linkedProgram.workingContextIdentity;
  result.computation.contextSnapshotIdentity = linkedProgram.contextSnapshotIdentity;
  result.computation.program = std::move(lowering.program);
  result.computation.parameters = std::move(lowering.parameters);
  result.computation.debugMap = std::move(lowering.debugMap);
  result.computation.stages.reserve(executable.program.stages.size());
  result.computation.moduleIdentities.reserve(executable.program.stages.size());
  for(const auto& stage : executable.program.stages) {
    result.computation.stages.push_back({
      stage.instanceName,
      stage.methodIdentity,
      stage.moduleIdentity,
      stage.entryFunction,
      stage.domain
    });
    result.computation.moduleIdentities.push_back(stage.moduleIdentity);
  }
  const std::string identityInput =
    "phos-color-computation-v0:linked=" + result.computation.linkedProgramIdentity +
    ":executable=" + result.computation.normalizedExecutableProgramIdentity +
    ":color-program=" + result.computation.program.identity +
    ":working-context=" + result.computation.workingContextIdentity;
  result.computation.identity = phosDigestIdentity("phc", identityInput);
  return result;
}

coloragent::CallableTargetArtifactGenerationResult compileColorComputationCallableArtifact(
  const PhosColorComputation& computation,
  const coloragent::CallableColorFragmentTargetContract& target
) {
  coloragent::CallableTargetArtifactGenerationResult result;
  if(computation.identity.empty() || computation.program.identity.empty()) {
    result.processorCompilation.status = coloragent::ExecutionStatus::invalidProgram;
    result.processorCompilation.reason =
      "Phos colour computation target lowering requires computation and ColorProgram identities";
    result.fragmentGeneration.status = coloragent::CallableColorFragmentGenerationStatus::invalidProgram;
    result.fragmentGeneration.reason = result.processorCompilation.reason;
    result.diagnostics.push_back(result.processorCompilation.reason);
    return result;
  }
  return coloragent::compileCallableTargetArtifact(computation.program, target, computation.identity);
}

ExecutableProgramResult normalizeExecutableProgram(const LinkedProgram& program) {
  ExecutableProgramResult result;
  if(program.identity.empty()) {
    result.diagnostics.push_back(makeError(
      "phos.exec.linked-identity",
      "normalized executable Phos program requires a linked-program identity"
    ));
    return result;
  }
  if(program.workingContextIdentity.empty()) {
    result.diagnostics.push_back(makeError(
      "phos.exec.working-context",
      "normalized executable Phos program requires a resolved working context identity"
    ));
    return result;
  }
  if(program.stages.size() != program.invocations.size()) {
    result.diagnostics.push_back(makeError(
      "phos.exec.linked-shape",
      "normalized executable Phos program stage count does not match invocation count"
    ));
    return result;
  }

  result.program.linkedProgramIdentity = program.identity;
  result.program.workingContextIdentity = program.workingContextIdentity;
  result.program.contextSnapshotIdentity = program.contextSnapshotIdentity;
  result.program.stages.reserve(program.stages.size());

  std::ostringstream identityInput;
  identityInput << "phos-executable-program-v0:linked=" << program.identity
    << ":working-context=" << program.workingContextIdentity;
  for(std::size_t index = 0; index < program.stages.size(); ++index) {
    const auto& stage = program.stages[index];
    const auto& invocation = program.invocations[index];
    ExecutableProgramStage executableStage;
    executableStage.instanceName = stage.instanceName;
    executableStage.methodIdentity = stage.methodIdentity;
    executableStage.moduleIdentity = stage.moduleIdentity;
    executableStage.entryFunction = stage.entryFunction;
    executableStage.domain = invocation.domain;
    result.program.stages.push_back(executableStage);
    identityInput << ";stage=" << executableStage.instanceName
      << ":" << executableStage.methodIdentity
      << ":module=" << executableStage.moduleIdentity
      << ":" << executableStage.entryFunction
      << ":domain=" << static_cast<std::uint32_t>(executableStage.domain);
  }
  result.program.identityInput = identityInput.str();
  result.program.identity = phosDigestIdentity("phe", result.program.identityInput);
  return result;
}

} // namespace ocl::phos
