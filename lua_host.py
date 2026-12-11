"""Run the reference harness with the LuaJIT DLL from a Windows Balatro install."""

import ctypes
import os
from pathlib import Path
import sys


def run(dll, script):
    with os.add_dll_directory(str(dll.parent)):
        lua = ctypes.CDLL(str(dll))
        lua.luaL_newstate.restype = ctypes.c_void_p
        lua.luaL_openlibs.argtypes = [ctypes.c_void_p]
        lua.luaL_loadfile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lua.lua_pcall.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lua.lua_tolstring.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lua.lua_tolstring.restype = ctypes.c_char_p
        lua.lua_close.argtypes = [ctypes.c_void_p]
        state = lua.luaL_newstate()
        if not state:
            raise RuntimeError("LuaJIT failed to allocate a state")
        try:
            lua.luaL_openlibs(state)
            status = lua.luaL_loadfile(state, str(script).encode("mbcs"))
            status = status or lua.lua_pcall(state, 0, 0, 0)
            if status:
                error = lua.lua_tolstring(state, -1, None)
                raise RuntimeError(error.decode("utf-8", errors="replace"))
        finally:
            lua.lua_close(state)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
