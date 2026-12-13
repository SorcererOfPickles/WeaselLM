
import os, site, sys

# First, drop system-sites related paths.
original_sys_path = sys.path[:]
known_paths = set()
for path in {'c:\\users\\zian xu\\documents\\deepseek-harness\\llm\\archloom-src\\archloom\\build\\_acc_dev2_venv', 'c:\\users\\zian xu\\documents\\deepseek-harness\\llm\\archloom-src\\archloom\\build\\_acc_dev2_venv\\lib\\site-packages'}:
    site.addsitedir(path, known_paths=known_paths)
system_paths = set(
    os.path.normcase(path)
    for path in sys.path[len(original_sys_path):]
)
original_sys_path = [
    path for path in original_sys_path
    if os.path.normcase(path) not in system_paths
]
sys.path = original_sys_path

# Second, add lib directories.
# ensuring .pth file are processed.
for path in ['C:\\Users\\Zian Xu\\Documents\\deepseek-harness\\llm\\archloom-src\\archloom\\pip-build-env-go83c34w\\overlay\\Lib\\site-packages', 'C:\\Users\\Zian Xu\\Documents\\deepseek-harness\\llm\\archloom-src\\archloom\\pip-build-env-go83c34w\\normal\\Lib\\site-packages']:
    assert not path in sys.path
    site.addsitedir(path)
