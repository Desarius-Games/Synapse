#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <unicode/ustring.h>
#include <unicode/unorm2.h>
#include <vector>
#include <cstdint>

// The only non-Blood text primitives are ICU NFC and Unicode regular expression spans
extern "C" int syn_gpu_spans(const uint8_t *pattern, size_t pattern_size, const uint8_t *text,
                  size_t size, uint8_t *out, size_t cap, uint64_t *ends, size_t slots) {
    if (size>8192 || cap>65536 || !size) { return -1; }
    UErrorCode status=U_ZERO_ERROR;
    std::vector<UChar> input(size+1),normalized(cap);
    int32_t units=0,bytes=0;
    u_strFromUTF8(input.data(),input.size(),&units,reinterpret_cast<const char*>(text),size,&status);
    auto nfc=unorm2_getNFCInstance(&status);
    if (U_FAILURE(status)) { return -2; }
    int length=unorm2_normalize(nfc,input.data(),units,normalized.data(),cap,&status);
    u_strToUTF8(reinterpret_cast<char*>(out),cap,&bytes,normalized.data(),length,&status);
    if (U_FAILURE(status)) { return -3; }
    int error=0;
    size_t off=0;
    auto re=pcre2_compile(pattern,pattern_size,PCRE2_UTF|PCRE2_UCP,&error,&off,nullptr);
    if (!re) { return -4; }
    auto data=pcre2_match_data_create_from_pattern(re,nullptr);
    if (!data) { pcre2_code_free(re); return -5; }
    size_t cursor=0,count=0;
    while (cursor<size_t(bytes) && count<slots) {
        auto matched=pcre2_match(re,out,bytes,cursor,PCRE2_ANCHORED,data,nullptr);
        if (matched<=0) { break; }
        auto offsets=pcre2_get_ovector_pointer(data);
        if (offsets[0]!=cursor || offsets[1]<=cursor) { break; }
        ends[count++]=cursor=offsets[1];
    }
    pcre2_match_data_free(data);
    pcre2_code_free(re);
    return cursor==size_t(bytes)?int(count):-6;
}
