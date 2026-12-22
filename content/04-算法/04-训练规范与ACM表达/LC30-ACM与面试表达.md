# ACM 输入输出与面试表达

[[01-课程与知识笔记/算法与ACM/00-开始这里|刷题首页]] · [[LC30-Python检查表|Python 自查]] · [[LC30-题目总库.base#ACM待练|待练题]] · [[01-课程与知识笔记/算法与ACM/01-阶段与周计划/06-投递期(02.15起)-CodeTop高频与60分钟笔试模拟|投递期训练]]

第一轮每约 4 题改写 1 题，共约 20～25 次。第二轮每练习日独立写 1 题，每周至少一次选有正式输入输出要求的陌生在线题。投递后周二和周六各做一次双题模拟。

## 多组与 EOF 模板

**00 · A+B 热身**　每行两个整数，遇到空白行跳过，读到文件结束。输入两行 `1 2` 和 `-3 5`，中间留空行，预期分两行输出 `3` 和 `2`。

```python
import sys

for line in sys.stdin:
    if line.strip():
        a, b = map(int, line.split())
        print(a + b)
```

**按 T 组读取**　只有题面明确第一行是组数时才先读 T。每次重新初始化状态。

```python
for _ in range(int(input())):
    a, b = map(int, input().split())
    print(a + b)
```

**字符串**　LC 3 可用 `sys.stdin.readline().rstrip("\r\n")` 保留有效空格。题目允许空字符串时不能直接跳过空行。

## 可选练习包

有 `ACM-Python.zip` 时解压，在含 `check.py` 的目录运行，按原计划使用 Python 3.8 或以上。00 预期 4/4。再读 `01/题目.md`，将程序写到 `01/main.py`。

```bash
python3 check.py 00
python3 01/main.py < 01/1.in
python3 check.py 01
```

下一题替换两位编号。练习包的格式以包内题目为准。没有练习包可直接使用下面的示例或按周计划自拟输入输出。样例比对只能检查输出，复杂度与建模还要自己说明。

## 从两数之和改成完整程序

**下面的输入输出格式是本笔记自行约定的练习格式，不是 LeetCode 原题格式。**首行是 `n target`，随后输入 `n` 个整数；输出两个从0开始的下标，找不到则输出 `-1 -1`。LC 1 是首日 ACM 01。先自己写，卡住时再看下方程序。

保存为 `main.py`：

```python
import sys


def two_sum(nums, target):
    seen = {}
    for i, x in enumerate(nums):
        if target - x in seen:
            return seen[target - x], i
        seen[x] = i
    return -1, -1


def solve():
    data = list(map(int, sys.stdin.buffer.read().split()))
    n, target = data[:2]
    nums = data[2:2 + n]
    print(*two_sum(nums, target))


if __name__ == "__main__":
    solve()
```

输入 `input.txt`：

```text
4 9
2 7 11 15
```

运行：

```bash
python3 main.py < input.txt
```

应输出：

```text
0 1
```

`two_sum()`负责算法，`solve()`负责输入输出。先用样例核对，再自测重复值、负数和无解；提交完整程序时不要打印数组括号、调试文字或额外提示。

## 其他输入形式怎么补

- **T组**：先读测试组数，再按每组长度读取；每组重新初始化哈希表、队列等状态。
- **EOF**：没有T时按题面读到输入结束，不能自行假设第一项就是组数。
- **字符串、矩阵**：区别整行与空白分隔；需要空格的字符串只去换行。矩阵按规定行列读取。
- **链表、树、图**：先按题面建节点或邻接表，再调用算法；空节点标记、边方向、节点编号和输出顺序都以题面为准，没有通用文本格式。

资料：[Python输入输出](https://docs.python.org/zh-cn/3/tutorial/inputoutput.html) · [sys标准输入输出](https://docs.python.org/zh-cn/3/library/sys.html#sys.stdin)。

## 怎么记录与口述

在**同一道题的题目笔记**中填写ACM改写、输入约定和边界，不另建一份复习成绩。复制旧算法再补I/O记“ACM改写”，不记新的独立刷题；从空白独立完成，才记为脱稿练习。题单内成绩按当时所在阶段记录。每天清单也不替代题目笔记成绩。

每题用60–90秒说明：为什么选这个方法、状态或不变量是什么、核心步骤为什么正确、时间/空间复杂度，以及一个边界例子。
