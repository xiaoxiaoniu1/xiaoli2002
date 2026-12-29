# ACM 模式在线练习入口与 Python 模板速查

[[01-课程与知识笔记/05-算法与ACM/00-开始这里|刷题首页]] · [[00-刷题小知识点总汇|刷题小知识点总汇]] · [[Python检查表|Python 自查]] · [[算法题目总库.base|题目总库]] · [[01-课程与知识笔记/05-算法与ACM/01-阶段与周计划/06-投递期(02.15起)-CodeTop高频与60分钟笔试模拟|投递期训练]]

> [!IMPORTANT] 核心原则：不用单独突击，跟着每日周计划最后一条在线链接「一天顺手点绿 1 道」即可！
> 每天上午刷完力扣后，直接点当天计划最后一行自带的**牛客 / 卡码网在线评测链接**去网页提交判题；通过后若想留存建链/建树/读矩阵代码，再粘回对应题卡的 `## ACM输入输出练习` 即可。

---

## 一、去哪三个网站练？（按从零入门 → 专题实战 → 大厂真题排序）

| 阶段 | 在线评测网站（直接点开做） | 练什么、怎么用 |
| :--- | :--- | :--- |
| **第 1 步：零基础破冰**<br>（共花 1 小时彻底学会读写） | **[牛客网 · OJ 在线编程常见输入输出练习场（11 题）](https://ac.nowcoder.com/acm/contest/5657)** | **最优先刷完这 11 道小短题！** 国内 80% 大厂机试直接用牛客网系统。把 A～K 这 11 道 A+B 与字符串排序刷成全绿 AC，就能一次摸透 `EOF`、`T 组`、`不定长行`、空格/逗号输出的全部判题脾气。 |
| **第 2 步：带教程跟练 + 数据结构 ACM 实战** | **[卡码网 KamaCoder（代码随想录配套 ACM 题库）](https://kamacoder.com/)** | • **不会写语法看第 1～18 题**：每道题网页旁直接自带 Python 输入输出语法教学，边看边在右侧提交判题。<br>• **链表 / 二叉树 / 图论实战**：已按天嵌入第 1～8 周每日计划（如 `19. 单链表反转`、`99. 计数孤岛`、`117. 软件构建`、`36. 网格路径和` 等），每天点当天链接提交 1 道即可！ |
| **第 3 步：大厂机试真题模拟**<br>（第 5 周起 & 2.15 投递期） | **[牛客网 · 公司真题笔试库](https://www.nowcoder.com/exam/company)** · **[华为机试 HJ 题库](https://www.nowcoder.com/exam/oj?page=1&tab=%E7%AE%97%E6%B3%95%E7%AF%87&topicId=37)** | 习惯纯白板环境：自己 `import sys`、`from collections import deque, defaultdict`、手写输入解析与边界打印，限时 60 分钟双题模拟。 |

---

## 多组与 EOF 模板

### 1. 不告诉你有几组，一直读到文件结束（EOF）
```python
import sys

for line in sys.stdin:
    line = line.strip()
    if not line:          # 过滤多余空行
        continue
    a, b = map(int, line.split())
    print(a + b)
```

### 2. 第一行明确给出测试组数 `T`
*(注意：每组循环内部必须重新初始化哈希表、图邻接表、`visited` 等状态！)*
```python
import sys
input = sys.stdin.readline  # 数据量大（>10^5 行）时比内置 input() 快数倍

t = int(input())
for _ in range(t):
    n, target = map(int, input().split())
    nums = list(map(int, input().split()))
    # 调用你的核心算法...
```

### 3. 每行不定长整数 / 遇到特殊标记（如 `0 0`）结束
```python
import sys

for line in sys.stdin:
    data = list(map(int, line.split()))
    if not data or (len(data) == 2 and data[0] == 0 and data[1] == 0):
        break
    # 例如行首 data[0] 是个数 n，后面 data[1:] 是元素
    ans = sum(data[1:])
    print(ans)
```

### 4. 字符串（需保留内部空格）与二维矩阵/字符网格
```python
import sys

# 1) 字符串题（如 LC 3 无重复字符的最长子串）：只去末尾换行符，保留内部有效空格！
s = sys.stdin.readline().rstrip("\r\n")

# 2) n 行 m 列整数矩阵（如 LC 54 螺旋矩阵）
n, m = map(int, sys.stdin.readline().split())
grid = [list(map(int, sys.stdin.readline().split())) for _ in range(n)]

# 3) n 行无空格紧密相连的字符网格（如 LC 200 岛屿数量，每行如 "11000"）
char_grid = [list(sys.stdin.readline().strip()) for _ in range(n)]
```

### 5. 纯数字题的「万能防换行坑神器」：`sys.stdin.read().split()`
当题目全是整数、但有的测试点把 `n` 个数写在一行、有的测试点拆成多行甚至夹杂空行时，直接一次性按空白切分全部 Token，用下标游标往后取，**永远不会因为空行或换行错位报错**：
```python
import sys


def solve():
    tokens = sys.stdin.read().split()
    if not tokens:
        return
    it = iter(tokens)
    n = int(next(it))
    target = int(next(it))
    nums = [int(next(it)) for _ in range(n)]
    # 算法与输出（用 join 或解包避免行末多余空格）
    ans = [0, 1]
    print(" ".join(map(str, ans)))


if __name__ == "__main__":
    solve()
```

### 6. 链表与二叉树：手写节点类 + 数组转链表 / 层序建树模板
笔试考链表或二叉树时，平台只给一串数字或带 `null / -1` 的层序序列，需要自己花 1 分钟建节点：
```python
from collections import deque


class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


def build_list(arr: list[int]) -> ListNode | None:
    dummy = cur = ListNode()
    for x in arr:
        cur.next = ListNode(x)
        cur = cur.next
    return dummy.next


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


def build_tree_level(tokens: list[str], null_token: str = "null") -> TreeNode | None:
    """按力扣/牛客常见层序序列（如 ['3','9','20','null','null','15','7']）建二叉树。"""
    if not tokens or tokens[0] == null_token:
        return None
    root = TreeNode(int(tokens[0]))
    q = deque([root])
    i = 1
    while q and i < len(tokens):
        node = q.popleft()
        if i < len(tokens) and tokens[i] != null_token:
            node.left = TreeNode(int(tokens[i]))
            q.append(node.left)
        i += 1
        if i < len(tokens) and tokens[i] != null_token:
            node.right = TreeNode(int(tokens[i]))
            q.append(node.right)
        i += 1
    return root
```

---

## 二、笔试最容易白丢分的 4 个输出细节

1. **严禁打印任何提示语或括号**：要求输出 `0 1`，绝不能直接 `print([0, 1])`（会打出 `[0, 1]` 带方括号和逗号直接判 `Wrong Answer`），统一用 `print(" ".join(map(str, ans)))` 或 `print(*ans)`。
2. **记得自己写 `import`**：力扣会自动帮你导入 `List, defaultdict, Counter, deque, heapq, inf`，但牛客/卡码网 ACM 模式是纯空文件，用到什么必须在第一行自己 `import`！
3. **大数据量防超时**：输入超过 `10^5` 行时，在文件头加一行 `input = sys.stdin.readline`；树/图深搜深度可能超 `1000` 层时，加 `sys.setrecursionlimit(200000)`（或优先写 BFS / 显式栈迭代）。
4. **本地终端快速自测法**（可选练习包 / 本地验证）：
   ```bash
   python3 main.py << 'EOF'
   4 9
   2 7 11 15
   EOF
   ```

## 可选练习包

若本地有离线 `ACM-Python.zip` 练习包，可在解压目录用 `python3 check.py 00` 本地对拍；**日常更推荐直接在上方「牛客输入输出练习场」与「卡码网」在线提交判题**，通过后再将 AC 代码贴回对应题卡的 `## ACM输入输出练习` 留档即可。
