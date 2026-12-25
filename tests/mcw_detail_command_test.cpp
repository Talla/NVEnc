// MCWiener detail=on|off parser, equality, diagnostics and roundtrip. used_by: native port receipt.
// rules: actual shared parser and serializer, no GPU, explicit error cases.
#include "../NVEncCore/rgy_cmd.h"
#include <iostream>
#include <stdexcept>
static void require(bool x,const char* why){if(!x)throw std::runtime_error(why);}
static int parse_one(RGYParamVpp *v,const tstring& value){sArgsData args;const TCHAR* argv[]={_T("--vpp-mcwiener"),value.c_str()};int i=0;return parse_one_vpp_option(_T("vpp-mcwiener"),argv,i,2,v,&args);}
int main(){try{int positive=0,negative=0;
    for(const TCHAR* mode:{_T("plain"),_T("box")})for(const TCHAR* detail:{_T(""),_T("off"),_T("on")}){
        const tstring base=tstring(_T("mode="))+mode+_T(",profile=C:/profile with spaces/model.json,pp=SIM,iso=fixture,strength=0.25");
        RGYParamVpp v,def,back;require(parse_one(&v,*detail?base+_T(",detail=")+detail:base)==0,"valid detail accepted");
        const bool on=tstring(detail)==_T("on");require(v.mcw.detail==on,"parsed value and default off");
        auto cmd=gen_cmd(&v,&def,false);require((cmd.find(_T(",detail=on"))!=tstring::npos)==on,"serialized only when on");require(on||cmd.find(_T("detail"))==tstring::npos,"old string kept when off");
        require((v.mcw.print().find(_T(", detail=on"))!=tstring::npos)==on,"diagnostics");require(on||v.mcw.print().find(_T("detail"))==tstring::npos,"old diagnostics when off");
        auto split=splitCommandLine(cmd.c_str());std::vector<const TCHAR*> argv;for(auto& s:split)if(!s.empty())argv.push_back(s.c_str());
        require(argv.size()==2,"quoted compound option");sArgsData args;int j=0;require(parse_one_vpp_option(_T("vpp-mcwiener"),argv.data(),j,int(argv.size()),&back,&args)==0,"roundtrip parses");require(v.mcw==back.mcw,"roundtrip equality");++positive;
    }
    {RGYParamVpp v;require(parse_one(&v,_T("mode=box,profile=a,pp=x,iso=y,DETAIL=on"))==0&&v.mcw.detail,"key case-insensitive like other keys");++positive;}
    {VppMCW a,b;b.detail=true;require(a!=b&&!(a==b),"detail takes part in equality");}
    const TCHAR* dn=_T("mode=box,profile=a,pp=x,iso=y,");
    for(const TCHAR* bad:{_T("detail="),_T("detail"),_T("detail=1"),_T("detail=true"),_T("detail=ON"),_T("detail=onx"),_T("detail=auto"),_T("detail=on,detail=on"),_T("detail=on,detail=off")}){RGYParamVpp v;require(parse_one(&v,tstring(dn)+bad)!=0,"bad detail rejected");++negative;}
    for(const TCHAR* bad:{_T("measure=m.json,detail=on"),_T("measure=m.json,detail=off"),_T("detail=on,measure=m.json"),_T("combine=a.json,profile=p.json,pp=x,iso=y,detail=on"),_T("combine=a.json,profile=p.json,pp=x,iso=y,detail=off"),_T("detail=on")}){RGYParamVpp v;require(parse_one(&v,bad)!=0,"detail with measure/combine or without mode rejected");++negative;}
    {RGYParamVpp v;require(parse_one(&v,_T("measure=m.json"))==0,"measure");require(parse_one(&v,tstring(dn)+_T("detail=on"))!=0,"mode+detail after measure rejected");++negative;}
    {RGYParamVpp v;require(parse_one(&v,tstring(dn)+_T("detail=on"))==0,"mode");require(parse_one(&v,_T("measure=m.json"))!=0,"measure after mode+detail rejected");++negative;}
    std::cout<<"{\"result\":\"PASS\",\"positive\":"<<positive<<",\"negative\":"<<negative<<"}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
