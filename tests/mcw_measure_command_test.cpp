// MCWiener measure= / combine= parser: option parsing, conflicts, @list files, gen_cmd round trip. used_by: bug-hunt fix round 2026-12-14.
// rules: actual shared parser and serializer, no GPU, explicit error cases.
#include "../NVEncCore/rgy_cmd.h"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
static void require(bool x, const char *why) { if (!x) throw std::runtime_error(why); }

static int parse_one(RGYParamVpp *v, const tstring& value) {
    sArgsData args;
    const TCHAR *argv[] = { _T("--vpp-mcwiener"), value.c_str() };
    int i = 0;
    return parse_one_vpp_option(_T("vpp-mcwiener"), argv, i, 2, v, &args);
}

static void write_file(const char *path, const std::string& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << bytes;
}

int main() {
    try {
        int positive = 0, negative = 0;
        // ---- round trips through gen_cmd (all options, defaults omitted) ----
        const TCHAR *good[] = {
            _T("measure=C:/out dir/clip a.json"),
            _T("measure=m.json,pp=com.fujifilm.f-log2,iso=6400"),
            _T("measure=m.json,pp=P,iso=I,camera=Cam X,make=Fujifilm,model=X-H2S,max_seconds=7.5,min_seconds=3,psd_every=2,probe_seconds=0,fit_fraction=0.6"),
            _T("combine=a.json;b c.json;d.json,profile=C:/p dir/profile.json,pp=P,iso=6400"),
            _T("combine=a.json,profile=p.json,pp=P,iso=I,camera=Cam,make=Mk,model=Md"),
        };
        for (const TCHAR *value : good) {
            RGYParamVpp v, def;
            require(parse_one(&v, value) == 0, "valid measure/combine accepted");
            const auto cmd = gen_cmd(&v, &def, false);
            auto split = splitCommandLine(cmd.c_str());
            std::vector<const TCHAR *> argv;
            for (auto& s : split) if (!s.empty()) argv.push_back(s.c_str());
            require(argv.size() == 2, "quoted single compound argument");
            RGYParamVpp back;
            sArgsData args;
            int j = 0;
            require(parse_one_vpp_option(_T("vpp-mcwiener"), argv.data(), j, int(argv.size()), &back, &args) == 0, "reparse serialized");
            require(back.mcwMeasure == v.mcwMeasure, "measure/combine parameters equal after round trip");
            require(back.mcwMeasure.enable != back.mcwMeasure.combineEnable, "exactly one of measure/combine");
            ++positive;
        }
        {   // values really parsed
            RGYParamVpp v;
            require(parse_one(&v, _T("measure=m.json,pp=P,iso=I,max_seconds=7.5,min_seconds=3,psd_every=2,probe_seconds=0,fit_fraction=0.6")) == 0, "parse");
            require(v.mcwMeasure.maxSeconds == 7.5 && v.mcwMeasure.minSeconds == 3.0 && v.mcwMeasure.psdEvery == 2
                    && v.mcwMeasure.probeSeconds == 0.0 && v.mcwMeasure.fitFraction == 0.6 && v.mcwMeasure.output == _T("m.json"), "option values");
            ++positive;
        }
        // ---- @list file: UTF-8 BOM, CRLF, comments, blank lines ----
        write_file("mcw_measure_command_test_list_bom.txt", std::string("\xEF\xBB\xBF" "a.json\r\n# comment\r\n\r\n  b c.json  \r\n"));
        {
            RGYParamVpp v;
            require(parse_one(&v, _T("combine=@mcw_measure_command_test_list_bom.txt,profile=p.json,pp=P,iso=I")) == 0, "list with BOM accepted");
            require(v.mcwMeasure.combineInputs.size() == 2 && v.mcwMeasure.combineInputs[0] == _T("a.json") && v.mcwMeasure.combineInputs[1] == _T("b c.json"), "BOM stripped, entries trimmed");
            ++positive;
        }
        write_file("mcw_measure_command_test_list_u16.txt", std::string("\xFF\xFE" "a\0.\0j\0s\0o\0n\0", 14));
        // ---- rejected options ----
        const TCHAR *bad[] = {
            _T("measure=m.json,profile=p.json"),                       // profile= with measure=
            _T("measure=m.json,out=p.json"),                           // out= with measure=
            _T("measure=m.json,mode=box"),                             // denoise option inside measure=
            _T("measure=m.json,strength=2"),
            _T("measure=m.json,combine=a.json,profile=p.json,pp=P,iso=I"), // measure + combine
            _T("measure=m.json,max_seconds=1,min_seconds=2"),          // max < min
            _T("measure=m.json,min_seconds=12"),                       // min above the default max
            _T("measure=m.json,max_seconds=0"),
            _T("measure=m.json,fit_fraction=0.95"),
            _T("measure=m.json,psd_every=0"),
            _T("measure=m.json,pp=P"),                                 // pp without iso
            _T("measure=m.json,measure=n.json"),                       // duplicate key
            _T("measure=m.json,bogus=1"),
            _T("combine=a.json,profile=p.json,pp=P"),                  // iso missing
            _T("combine=a.json,pp=P,iso=I"),                           // profile missing
            _T("combine=a.json,out=p.json,pp=P,iso=I"),                // out= is not an option
            _T("combine=a.json,profile=p.json,pp=P,iso=I,max_seconds=5"), // measure-only key
            _T("combine=@mcw_measure_command_test_missing_list.txt,profile=p.json,pp=P,iso=I"),
            _T("combine=@mcw_measure_command_test_list_u16.txt,profile=p.json,pp=P,iso=I"),
        };
        for (const TCHAR *value : bad) {
            RGYParamVpp v;
            require(parse_one(&v, value) != 0, "conflicting/invalid measure/combine rejected");
            ++negative;
        }
        // ---- conflicts across two --vpp-mcwiener options, in both orders ----
        {
            RGYParamVpp v;
            require(parse_one(&v, _T("mode=box,profile=a.json,pp=P,iso=I")) == 0, "mode accepted");
            require(parse_one(&v, _T("measure=m.json")) != 0, "measure after mode rejected");
            ++negative;
            require(parse_one(&v, _T("combine=a.json,profile=p.json,pp=P,iso=I")) != 0, "combine after mode rejected");
            ++negative;
        }
        {
            RGYParamVpp v;
            require(parse_one(&v, _T("measure=m.json")) == 0, "measure accepted");
            require(parse_one(&v, _T("mode=box,profile=a.json,pp=P,iso=I")) != 0, "mode after measure rejected");
            ++negative;
        }
        std::remove("mcw_measure_command_test_list_bom.txt");
        std::remove("mcw_measure_command_test_list_u16.txt");
        std::cout << "{\"result\":\"PASS\",\"positive\":" << positive << ",\"negative\":" << negative << "}\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
