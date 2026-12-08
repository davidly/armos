@echo off
setlocal
set "jump_table_flag=/jumptablerdata"
if /i "%VSCMD_ARG_TGT_ARCH%"=="arm64" set "jump_table_flag="
cl /DARMOS /W4 /wd4996 /wd4127 /nologo %jump_table_flag% armos.cxx arm64.cxx /DNDEBUG /I. /EHsc /Ot /Ox /Ob3 /Fa /FAs /Qpar /GS- /GF /Zi /link /OPT:REF user32.lib


