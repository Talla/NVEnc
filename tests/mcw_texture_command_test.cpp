// MCWiener texture=on|off parser, default, equality, diagnostics and roundtrip.
// rules: actual shared parser and serializer, no GPU, explicit error cases.
#include "../NVEncCore/rgy_cmd.h"
#include <iostream>
#include <stdexcept>
static void require(bool x,const char* why){if(!x)throw std::runtime_error(why);}
static int parse_one(RGYParamVpp *v,const tstring& value){sArgsData args;const TCHAR* argv[]={_T("--vpp-mcwiener"),value.c_str()};int i=0;return parse_one_vpp_option(_T("vpp-mcwiener"),argv,i,2,v,&args);}
int main(){try{int positive=0,negative=0;
    for(const TCHAR* mode:{_T("plain"),_T("box")})for(const TCHAR* texture:{_T(""),_T("off"),_T("on")}){
        const tstring base=tstring(_T("mode="))+mode+_T(",profile=C:/profile with spaces/model.json,pp=SIM,iso=fixture,strength=0.25");
        RGYParamVpp v,def,back;require(parse_one(&v,*texture?base+_T(",texture=")+texture:base)==0,"valid texture accepted");
        const bool on=tstring(texture)!=_T("off");require(v.mcw.texture==on,"parsed value and default on");
        auto cmd=gen_cmd(&v,&def,false);require((cmd.find(_T(",texture=off"))==tstring::npos)==on,"serialized only when off");
        require(v.mcw.print().find(on?_T(", texture=on"):_T(", texture=off"))!=tstring::npos,"diagnostics");
        auto split=splitCommandLine(cmd.c_str());std::vector<const TCHAR*> argv;for(auto& s:split)if(!s.empty())argv.push_back(s.c_str());
        require(argv.size()==2,"quoted compound option");sArgsData args;int j=0;require(parse_one_vpp_option(_T("vpp-mcwiener"),argv.data(),j,int(argv.size()),&back,&args)==0,"roundtrip parses");require(v.mcw==back.mcw,"roundtrip equality");++positive;
    }
    {RGYParamVpp v;require(parse_one(&v,_T("mode=box,profile=a,pp=x,iso=y,TEXTURE=off"))==0&&!v.mcw.texture,"key case-insensitive like other keys");++positive;}
    {VppMCW a,b;b.texture=false;require(a.texture&&a!=b&&!(a==b),"default on, part of equality");}
    const TCHAR* dn=_T("mode=box,profile=a,pp=x,iso=y,");
    for(const TCHAR* bad:{_T("texture="),_T("texture"),_T("texture=1"),_T("texture=true"),_T("texture=ON"),_T("texture=onx"),_T("texture=0.6"),_T("texture=on,texture=on"),_T("texture=on,texture=off"),_T("detail=on")}){RGYParamVpp v;require(parse_one(&v,tstring(dn)+bad)!=0,"bad texture rejected");++negative;}
    for(const TCHAR* bad:{_T("measure=m.json,texture=on"),_T("measure=m.json,texture=off"),_T("texture=on,measure=m.json"),_T("combine=a.json,profile=p.json,pp=x,iso=y,texture=off"),_T("texture=on")}){RGYParamVpp v;require(parse_one(&v,bad)!=0,"texture with measure/combine or without mode rejected");++negative;}
    std::cout<<"{\"result\":\"PASS\",\"positive\":"<<positive<<",\"negative\":"<<negative<<"}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
