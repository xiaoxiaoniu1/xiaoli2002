# Python 刷题准备清单

第一周先查容器和遍历。工具随题补齐，不提前上完整 Python 进阶课。

| 工具 | 用于什么 | 自测 |
|---|---|---|
| list、字符串、enumerate、切片 | 基本遍历与下标 | 是否能不用查语法完成两数之和、移动零？ |
| dict、set、Counter、defaultdict | 查找、计数、分组 | 会不会把列表直接当作字典键？ |
| deque | BFS 队列 | 能否写出入队、出队与分层？ |
| heapq | 堆与 Top K | 知道堆顶含义，以及维护大小为 k 的堆？ |
| bisect_left/right | 二分边界 | 不调用库时也能写出一种一致的二分？ |
| 递归、functools.cache | 搜索与 DP | 能说明递归返回值、终止条件、重复状态？ |
| sorted(key=...) | 区间排序等 | 是否理解排序键，而不是只记表达式？ |

## 容易踩的实现问题

不理解的项目在遇到时补，不需要一次全部展开。

- `[[0] * m] * n` 会共享内层列表；二维 DP 表应分别创建每行。
- 回溯保存答案时区分 `path` 和 `path.copy()`；保存同一引用会改变既有答案。
- 递归深度大的树/图考虑迭代写法，不把无限提高递归上限当成通用解法。
- 字典/集合使用可哈希的键；排序后的字符列表要转为 tuple 或其他可哈希表示。
- 切片、字符串拼接、成员查询都会影响复杂度；不要只数显式循环层数。
- 146 要理解并实现数据结构；DP 先写正确的状态表，再做空间压缩。

## ACM 输入输出

第一轮约每 4 题改写 1 题，第二轮每个练习日从空文件写 1 题，投递期每周 2 场双题模拟。[[LC30-ACM与面试表达|查看输入格式与边界]]。

参考：[Python 数据结构教程](https://docs.python.org/3/tutorial/datastructures.html)、[collections](https://docs.python.org/3/library/collections.html)、[heapq](https://docs.python.org/3/library/heapq.html)、[bisect](https://docs.python.org/3/library/bisect.html)、[functools](https://docs.python.org/3/library/functools.html)。
