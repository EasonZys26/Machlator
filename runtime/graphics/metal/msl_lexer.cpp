// MSL lexer (msl_lexer.hpp).

#include "msl_lexer.hpp"

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace machlator::gfx::metal::msl {

bool tokenize(const std::string& src, std::vector<Token>& out, std::string& err) {
    out.clear();
    err.clear();
    uint32_t line = 1, col = 1;
    size_t i = 0;
    const size_t n = src.size();
    auto fail = [&](uint32_t l, uint32_t c, const std::string& m) {
        err = std::to_string(l) + ":" + std::to_string(c) + ": " + m;
        return false;
    };
    auto advance = [&](size_t k) {
        for (size_t j = 0; j < k && i < n; ++j, ++i) {
            if (src[i] == '\n') {
                ++line;
                col = 1;
            } else {
                ++col;
            }
        }
    };
    static const char* const kPuncts[] = {
        "...", "<<=", ">>=", "::", "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "+=", "-=", "*=", "/=",
        "%=", "&=", "|=", "^=", "{", "}", "(", ")", "[", "]", ";", ",", ".", "?", ":", "+", "-", "*", "/", "%", "&",
        "|", "^", "~", "!", "=", "<", ">", "#"};
    while (i < n) {
        const char c = src[i];
        if (std::isspace(static_cast<unsigned char>(c))) {
            advance(1);
            continue;
        }
        Token t;
        t.loc = {line, col};
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            size_t j = i;
            while (j < n && (std::isalnum(static_cast<unsigned char>(src[j])) || src[j] == '_')) ++j;
            t.kind = Token::Ident;
            t.text = src.substr(i, j - i);
            advance(j - i);
            out.push_back(std::move(t));
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c)) ||
            (c == '.' && i + 1 < n && std::isdigit(static_cast<unsigned char>(src[i + 1])))) {
            size_t j = i;
            const bool bin = c == '0' && i + 2 < n && (src[i + 1] == 'b' || src[i + 1] == 'B') && (src[i + 2] == '0' || src[i + 2] == '1');
            const bool hex = bin || (c == '0' && i + 1 < n && (src[i + 1] == 'x' || src[i + 1] == 'X'));
            bool is_float = false;
            uint64_t bits = 0;
            if (bin) {
                for (j += 2; j < n && (src[j] == '0' || src[j] == '1'); ++j) {
                    if (bits >> 63) return fail(line, col, "binary literal of more than 64 bits");
                    bits = bits << 1 | static_cast<uint64_t>(src[j] - '0');
                }
            } else if (hex) {
                j += 2;
                while (j < n && std::isxdigit(static_cast<unsigned char>(src[j]))) ++j;
                if (j < n && (src[j] == '.' || src[j] == 'p' || src[j] == 'P')) {  // 0x1.8p-2
                    is_float = true;
                    if (src[j] == '.') ++j;
                    while (j < n && std::isxdigit(static_cast<unsigned char>(src[j]))) ++j;
                    size_t k = j + 1;
                    if (k < n && (src[k] == '+' || src[k] == '-')) ++k;
                    if (j >= n || (src[j] != 'p' && src[j] != 'P') || k >= n || !std::isdigit(static_cast<unsigned char>(src[k]))) {
                        return fail(line, col, "hexadecimal floating literal without an exponent");
                    }
                    for (j = k; j < n && std::isdigit(static_cast<unsigned char>(src[j]));) ++j;
                }
            } else {
                while (j < n && std::isdigit(static_cast<unsigned char>(src[j]))) ++j;
                if (j < n && src[j] == '.') {
                    is_float = true;
                    ++j;
                    while (j < n && std::isdigit(static_cast<unsigned char>(src[j]))) ++j;
                }
                if (j < n && (src[j] == 'e' || src[j] == 'E')) {
                    size_t k = j + 1;
                    if (k < n && (src[k] == '+' || src[k] == '-')) ++k;
                    if (k < n && std::isdigit(static_cast<unsigned char>(src[k]))) {
                        is_float = true;
                        j = k;
                        while (j < n && std::isdigit(static_cast<unsigned char>(src[j]))) ++j;
                    }
                }
            }
            std::string digits = src.substr(i, j - i);
            if (bin) {  // read below as the hexadecimal literal of the same value
                char buf[24];
                std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(bits));
                digits = buf;
            }
            std::string suffix;
            while (j < n && (std::isalnum(static_cast<unsigned char>(src[j])) || src[j] == '_')) suffix += src[j++];
            t.text = src.substr(i, j - i);
            if (is_float) {
                t.kind = Token::FloatLit;
                t.float_value = std::strtod(digits.c_str(), nullptr);
                if (suffix == "f" || suffix == "F") {
                    t.float_suffix = 'f';
                } else if (suffix == "h" || suffix == "H") {
                    t.float_suffix = 'h';
                } else if (!suffix.empty()) {
                    return fail(t.loc.line, t.loc.col, "unsupported floating literal suffix '" + suffix + "'");
                }
            } else {
                if (!hex && (suffix == "f" || suffix == "F" || suffix == "h" || suffix == "H")) {
                    // `1f` is not C++ but some generators write it; read it as the floating value.
                    t.kind = Token::FloatLit;
                    t.float_value = std::strtod(digits.c_str(), nullptr);
                    t.float_suffix = static_cast<char>(std::tolower(static_cast<unsigned char>(suffix[0])));
                } else {
                    t.kind = Token::IntLit;
                    errno = 0;
                    const bool octal = !hex && digits.size() > 1 && digits[0] == '0';
                    t.int_value = std::strtoull(digits.c_str(), nullptr, hex ? 16 : (octal ? 8 : 10));
                    if (errno == ERANGE) {
                        return fail(t.loc.line, t.loc.col, "integer literal '" + t.text + "' does not fit 64 bits");
                    }
                    // C++: the first type of int, [uint,] long, [ulong] the value fits; the unsigned ones for a hex / octal
                    // literal or a u suffix only.
                    std::string sfx;
                    for (char ch : suffix) sfx += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    if (!sfx.empty() && sfx != "u" && sfx != "l" && sfx != "ul" && sfx != "lu") {
                        return fail(t.loc.line, t.loc.col, "unsupported integer literal suffix '" + suffix + "'");
                    }
                    t.is_unsigned = sfx.find('u') != std::string::npos;
                    t.is_long = sfx.find('l') != std::string::npos;
                    const bool may_be_unsigned = t.is_unsigned || hex || octal;
                    if (!t.is_long && t.int_value > 0x7FFFFFFFull) {
                        if (may_be_unsigned && t.int_value <= 0xFFFFFFFFull) {
                            t.is_unsigned = true;
                        } else {
                            t.is_long = true;
                        }
                    }
                    if (t.is_long && t.int_value > 0x7FFFFFFFFFFFFFFFull) {
                        if (!may_be_unsigned) {
                            return fail(t.loc.line, t.loc.col, "integer literal '" + t.text + "' does not fit a long");
                        }
                        t.is_unsigned = true;
                    }
                }
            }
            advance(j - i);
            out.push_back(std::move(t));
            continue;
        }
        if (c == '"' || c == '\'') return fail(line, col, "string and character literals are not supported");
        bool matched = false;
        for (const char* p : kPuncts) {
            const size_t len = std::char_traits<char>::length(p);
            if (src.compare(i, len, p) == 0) {
                t.kind = Token::Punct;
                t.text = p;
                advance(len);
                matched = true;
                break;
            }
        }
        if (!matched) return fail(line, col, std::string("unexpected character '") + c + "'");
        out.push_back(std::move(t));
    }
    Token e;
    e.kind = Token::End;
    e.loc = {line, col};
    out.push_back(e);
    return true;
}

}  // namespace machlator::gfx::metal::msl
