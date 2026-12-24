rawread.exe opens RAW files that rawpy cannot decode yet, such as Nikon High Efficiency (HE and HE*).
Relight runs it by itself. You never need to start it.

It is rawread.cpp built together with LibRaw, unchanged, which is used here under the CDDL 1.0 licence
(LibRaw-COPYRIGHT.txt and LibRaw-LICENSE.CDDL.txt).

LibRaw's source:  https://github.com/LibRaw/LibRaw
Exact version:    59790e6a78a2764cd75cdb3e5b7301d01acc8642  (19 December 2026)
Rebuild:          build.ps1 <LibRaw folder>   (needs the Visual Studio C++ Build Tools)

When a later rawpy reads these files, this folder can be deleted.
