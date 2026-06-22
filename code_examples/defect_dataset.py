"""
Synthetic Python defect dataset for defect detection experiments.
Each sample has:  code (str), has_bug (bool), bug_type (str)

Bug types covered (matching Table 2 in paper):
  - null_deref      : missing None check
  - div_zero        : potential ZeroDivisionError
  - index_oob       : index out of bounds
  - type_error      : type mismatch in operation
  - logic_error     : wrong operator / boundary condition
  - resource_leak   : file/connection not closed
  - unused_var      : variable assigned but never used
  - infinite_loop   : loop that never terminates under some input
"""

SAMPLES = [
    # ── null_deref ──────────────────────────────────────────────────────────
    {
        "id": "D001",
        "code": "def get_name(user):\n    return user['name'].upper()\n",
        "has_bug": True,
        "bug_type": "null_deref",
        "description": "user may be None; no check before subscript",
    },
    {
        "id": "D002",
        "code": "def get_name(user):\n    if user is None:\n        return ''\n    return user['name'].upper()\n",
        "has_bug": False,
        "bug_type": "null_deref",
        "description": "correctly handles None",
    },
    {
        "id": "D003",
        "code": "def first_char(s):\n    return s[0]\n",
        "has_bug": True,
        "bug_type": "null_deref",
        "description": "s may be None or empty",
    },
    {
        "id": "D004",
        "code": "def first_char(s):\n    if not s:\n        return ''\n    return s[0]\n",
        "has_bug": False,
        "bug_type": "null_deref",
        "description": "correctly guards empty/None",
    },
    # ── div_zero ────────────────────────────────────────────────────────────
    {
        "id": "D005",
        "code": "def average(lst):\n    return sum(lst) / len(lst)\n",
        "has_bug": True,
        "bug_type": "div_zero",
        "description": "ZeroDivisionError when lst is empty",
    },
    {
        "id": "D006",
        "code": "def average(lst):\n    if not lst:\n        return 0.0\n    return sum(lst) / len(lst)\n",
        "has_bug": False,
        "bug_type": "div_zero",
        "description": "guards empty list",
    },
    {
        "id": "D007",
        "code": "def ratio(a, b):\n    return a / b\n",
        "has_bug": True,
        "bug_type": "div_zero",
        "description": "b may be zero",
    },
    {
        "id": "D008",
        "code": "def ratio(a, b):\n    if b == 0:\n        raise ValueError('b must not be zero')\n    return a / b\n",
        "has_bug": False,
        "bug_type": "div_zero",
        "description": "raises ValueError for zero denominator",
    },
    # ── index_oob ───────────────────────────────────────────────────────────
    {
        "id": "D009",
        "code": "def last(lst):\n    return lst[len(lst)]\n",
        "has_bug": True,
        "bug_type": "index_oob",
        "description": "off-by-one: should be len(lst)-1",
    },
    {
        "id": "D010",
        "code": "def last(lst):\n    if not lst:\n        return None\n    return lst[-1]\n",
        "has_bug": False,
        "bug_type": "index_oob",
        "description": "uses -1 index correctly",
    },
    {
        "id": "D011",
        "code": "def nth(lst, n):\n    return lst[n]\n",
        "has_bug": True,
        "bug_type": "index_oob",
        "description": "n may exceed list length",
    },
    {
        "id": "D012",
        "code": "def nth(lst, n):\n    if n < 0 or n >= len(lst):\n        return None\n    return lst[n]\n",
        "has_bug": False,
        "bug_type": "index_oob",
        "description": "validates index range",
    },
    # ── type_error ──────────────────────────────────────────────────────────
    {
        "id": "D013",
        "code": "def add_suffix(name, num):\n    return name + num\n",
        "has_bug": True,
        "bug_type": "type_error",
        "description": "concatenating str + int raises TypeError",
    },
    {
        "id": "D014",
        "code": "def add_suffix(name, num):\n    return name + str(num)\n",
        "has_bug": False,
        "bug_type": "type_error",
        "description": "converts int to str before concatenation",
    },
    {
        "id": "D015",
        "code": "def double(x):\n    return x * '2'\n",
        "has_bug": True,
        "bug_type": "type_error",
        "description": "multiplying number by string literal '2'",
    },
    {
        "id": "D016",
        "code": "def double(x):\n    return x * 2\n",
        "has_bug": False,
        "bug_type": "type_error",
        "description": "correct multiplication",
    },
    # ── logic_error ─────────────────────────────────────────────────────────
    {
        "id": "D017",
        "code": "def is_even(n):\n    return n % 2 == 1\n",
        "has_bug": True,
        "bug_type": "logic_error",
        "description": "returns True for odd numbers, logic inverted",
    },
    {
        "id": "D018",
        "code": "def is_even(n):\n    return n % 2 == 0\n",
        "has_bug": False,
        "bug_type": "logic_error",
        "description": "correct even check",
    },
    {
        "id": "D019",
        "code": "def clamp(val, lo, hi):\n    if val < lo:\n        return lo\n    if val > hi:\n        return hi\n    return val\n",
        "has_bug": False,
        "bug_type": "logic_error",
        "description": "correct clamp",
    },
    {
        "id": "D020",
        "code": "def clamp(val, lo, hi):\n    if val < lo:\n        return hi   # swapped\n    if val > hi:\n        return lo   # swapped\n    return val\n",
        "has_bug": True,
        "bug_type": "logic_error",
        "description": "lo and hi are swapped in returns",
    },
    # ── resource_leak ───────────────────────────────────────────────────────
    {
        "id": "D021",
        "code": "def read_file(path):\n    f = open(path)\n    data = f.read()\n    return data\n",
        "has_bug": True,
        "bug_type": "resource_leak",
        "description": "file not closed; resource leak",
    },
    {
        "id": "D022",
        "code": "def read_file(path):\n    with open(path) as f:\n        return f.read()\n",
        "has_bug": False,
        "bug_type": "resource_leak",
        "description": "uses context manager; file always closed",
    },
    {
        "id": "D023",
        "code": "def write_file(path, data):\n    f = open(path, 'w')\n    f.write(data)\n",
        "has_bug": True,
        "bug_type": "resource_leak",
        "description": "file opened for write but never closed",
    },
    {
        "id": "D024",
        "code": "def write_file(path, data):\n    with open(path, 'w') as f:\n        f.write(data)\n",
        "has_bug": False,
        "bug_type": "resource_leak",
        "description": "correct context manager usage",
    },
    # ── unused_var ──────────────────────────────────────────────────────────
    {
        "id": "D025",
        "code": "def compute(a, b):\n    result = a + b\n    extra = a - b  # never used\n    return result\n",
        "has_bug": True,
        "bug_type": "unused_var",
        "description": "variable 'extra' assigned but never used",
    },
    {
        "id": "D026",
        "code": "def compute(a, b):\n    return a + b\n",
        "has_bug": False,
        "bug_type": "unused_var",
        "description": "clean; no unused variables",
    },
    {
        "id": "D027",
        "code": "def greet(name):\n    greeting = 'Hello'\n    msg = f'{greeting}, {name}!'\n    return msg\n",
        "has_bug": False,
        "bug_type": "unused_var",
        "description": "all vars used",
    },
    {
        "id": "D028",
        "code": "def greet(name):\n    greeting = 'Hello'\n    unused = 42\n    msg = f'{greeting}, {name}!'\n    return msg\n",
        "has_bug": True,
        "bug_type": "unused_var",
        "description": "'unused' never referenced",
    },
    # ── infinite_loop ───────────────────────────────────────────────────────
    {
        "id": "D029",
        "code": "def count_down(n):\n    while n > 0:\n        print(n)\n    return 0\n",
        "has_bug": True,
        "bug_type": "infinite_loop",
        "description": "n is never decremented; infinite loop",
    },
    {
        "id": "D030",
        "code": "def count_down(n):\n    while n > 0:\n        print(n)\n        n -= 1\n    return 0\n",
        "has_bug": False,
        "bug_type": "infinite_loop",
        "description": "n correctly decremented each iteration",
    },
    # ── extra null_deref / logic_error samples for balance ──────────────────
    {
        "id": "D031",
        "code": "def safe_sqrt(x):\n    import math\n    return math.sqrt(x)\n",
        "has_bug": True,
        "bug_type": "logic_error",
        "description": "raises ValueError for negative x",
    },
    {
        "id": "D032",
        "code": "def safe_sqrt(x):\n    import math\n    if x < 0:\n        return float('nan')\n    return math.sqrt(x)\n",
        "has_bug": False,
        "bug_type": "logic_error",
        "description": "handles negative input",
    },
    {
        "id": "D033",
        "code": "def pop_first(lst):\n    return lst.pop(0)\n",
        "has_bug": True,
        "bug_type": "index_oob",
        "description": "IndexError when list is empty",
    },
    {
        "id": "D034",
        "code": "def pop_first(lst):\n    if not lst:\n        return None\n    return lst.pop(0)\n",
        "has_bug": False,
        "bug_type": "index_oob",
        "description": "guards empty list",
    },
    {
        "id": "D035",
        "code": "def factorial(n):\n    if n == 0:\n        return 1\n    return n * factorial(n - 1)\n",
        "has_bug": False,
        "bug_type": "logic_error",
        "description": "correct recursive factorial",
    },
    {
        "id": "D036",
        "code": "def factorial(n):\n    if n == 1:\n        return 1\n    return n * factorial(n - 1)\n",
        "has_bug": True,
        "bug_type": "logic_error",
        "description": "base case n==1 misses n==0; infinite recursion for n=0",
    },
    {
        "id": "D037",
        "code": "def parse_int(s):\n    return int(s)\n",
        "has_bug": True,
        "bug_type": "type_error",
        "description": "raises ValueError/TypeError for non-numeric string",
    },
    {
        "id": "D038",
        "code": "def parse_int(s):\n    try:\n        return int(s)\n    except (ValueError, TypeError):\n        return None\n",
        "has_bug": False,
        "bug_type": "type_error",
        "description": "safely parses with exception handling",
    },
    {
        "id": "D039",
        "code": "def merge(a, b):\n    result = a\n    result.extend(b)\n    return result\n",
        "has_bug": True,
        "bug_type": "logic_error",
        "description": "mutates the input list 'a' as side effect",
    },
    {
        "id": "D040",
        "code": "def merge(a, b):\n    return list(a) + list(b)\n",
        "has_bug": False,
        "bug_type": "logic_error",
        "description": "creates new list; no side effects",
    },
]
