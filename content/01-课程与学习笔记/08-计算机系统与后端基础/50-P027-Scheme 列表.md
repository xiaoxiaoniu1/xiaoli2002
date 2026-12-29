# P027 Scheme 列表

- **原片标题**：UC Berkeley CS61A（2024）P27 Scheme 列表（对应原课第 29 讲 Scheme Lists）
- **原片链接**：[https://www.bilibili.com/video/BV1sy411z7nA/?p=27](https://www.bilibili.com/video/BV1sy411z7nA/?p=27)（`BV1sy411z7nA`，分 P：`P27`）
- **原片时长**：`00:24:44`（`1484s`）
- **字幕与核实来源**：原片精翻中英双语硬字幕 + 完整原声核听 + 原片关键帧逐帧视觉核验
- **生成日期**：2026-12-29
- **配图目录**：`figures/P027/`

[课程目录](课程目录.md) | 上一讲：[P026 Scheme 入门](P026-Scheme%20入门.md) | 下一讲：[P028 计算器](P028-计算器.md)

---

## 一、Scheme 列表的本质：单向链表与盒指针结构

### 1.1 `cons`、`car`、`cdr` 与 `nil`

[00:00:00–00:02:58](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=0) Python 内置了列表、元组、字典、集合等多种容器，而 Scheme 的核心复合数据结构高度统一：**只有列表，且每一个 Scheme 列表在底层都是单向链表**（结构上完全对应前期在 Python 中实现的 `Link` 链表类）。

由于 Lisp 诞生于 20 世纪 50 年代末，历史上保留了一组以机器寄存器缩写命名的经典列表原语：

- **`cons`**：二参构造过程，用来创建一个新的链表节点（pair）。**第一个参数可以是任意值**（数字、符号甚至另一个列表），**第二个参数必须是另一个链表（`cons`）或空列表 `nil`**，才能构成标准列表。
- **`car`**：返回列表的**第一个元素**（等价于 `Link.first`）。
- **`cdr`**（读作 *could-er*）：返回去掉首元素后的**剩余子列表**（等价于 `Link.rest`）。
- **`nil`**：内置符号，求值为**空列表**。

在盒指针图（box-and-pointer diagram）中，每个 `cons` 节点画成一个左右两格的矩形：左格存首元素（或指向子表的指针），右格存指向下一节点的箭头；当右格为 `nil` 时，常以斜线或 `()` 标记链表终止。但是，**Scheme 解释器的标准打印方式会隐藏底层链表节点，只用一对圆括号和空格把元素顺次列出来**：

```scheme
(cons 1 (cons 2 nil))                 ; => (1 2)
(define x (cons 1 (cons 2 nil)))
(car x)                               ; => 1
(cdr x)                               ; => (2)  <-- 注意是单元素列表，不是数字 2
(cons 1 (cons 2 (cons 3 (cons 4 nil)))) ; => (1 2 3 4)
```

![](figures/P027/01_scheme_lists_cons_car_cdr_nil.png)
[00:00:00–00:02:58](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=0) 读图提示：对照右侧盒指针图与左侧 REPL 输出，确认 `(cons 2 nil)` 的尾格斜线表示 `nil`，以及四层嵌套 `cons` 在底层是 4 节点链表、打印时却扁平显示为 `(1 2 3 4)`。

### 1.2 平铺追加、嵌套子表与结构共享

[00:03:00–00:05:49](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=180) 为了让读者直观看穿打印输出背后的真实指针拓扑，主讲人切换到 CS61A Web 解释器（`code.cs61a.org`），使用该环境特有的可视化过程 `(draw <list>)` 对比了三种极易混淆的 `cons` 构造。

先令 `s` 为 `(cons 1 (cons 2 nil))`，即 `(1 2)`：

1. **逐个前插（平铺 4 元素列表）**：`(cons 3 s)` 得 `(3 1 2)`，再外包一层 `(cons 4 (cons 3 s))` 得 `(4 3 1 2)`。调用 `(draw ...)` 可见四个节点排成一条直线：`4 -> 3 -> 1 -> 2 -> ()`。
2. **首参传入列表（嵌套 3 元素列表）**：如果把 `(cons 4 (cons 3 nil))` 作为 `cons` 的**第一参数**接到 `s` 前面，即 `(cons (cons 4 (cons 3 nil)) s)`，结果打印为 `((4 3) 1 2)`。这个列表的长度是 **3** 而非 4：
   - 第 1 个元素本身是子列表 `(4 3)`，故 `(car (cons (cons 4 (cons 3 nil)) s))` 返回 `(4 3)`，再取一层 `car` 得数字 `4`；
   - 第 2 个元素是数字 `1`，第 3 个元素是数字 `2`。

![](figures/P027/02_draw_flat_vs_nested_cons.png)
[00:03:00–00:05:10](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=180) 读图提示：上下对照两张盒指针图——上方 4 格直线对应 `(4 3 1 2)`；下方外层只有 3 格，第 1 格的 `car` 指针向下指向独立子链 `4 -> 3 -> ()`，直观解释了为什么结果是 `((4 3) 1 2)`。

3. **结构共享（Structural sharing）**：如果执行 `(cons s (cons s nil))`，结果打印为 `((1 2) (1 2))`。用 `(draw ...)` 检查内存结构会发现：外层只有两个 `cons` 节点，它们的左格指针**共同指向内存中同一条 `1 -> 2 -> ()` 链表**，并没有复制两份 `1` 和 `2`。

![](figures/P027/03_draw_shared_sublist_structure.png)
[00:05:11–00:05:49](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=311) 读图提示：观察上方两个外层节点的左格箭头汇聚指向下方同一条 `1 -> 2` 链表，印证 `cons` 只存指针引用、不拷贝子表。

> [!warning] `car` 与 `cdr` 的返回类型边界
> 对非空列表 `x = (1 2)`，`(car x)` 返回首元素 `1`（剥掉一层列表），而 `(cdr x)` 返回剩余子表 `(2)`（依然是列表）；对单元素列表 `(2)` 再取 `cdr`，才得到空列表 `nil`（打印为 `()`）。写递归时若把 `(cdr x)` 误当成单个元素去参与算术运算，就会立刻触发类型错误。

---

## 二、列表谓词与 `list` 构造器

[00:05:50–00:07:02](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=350) 构造和遍历列表离不开内置谓词与快捷构造器：

- **`list?`**：判断参数是否为合法列表。`(list? s)` -> `#t`，`(list? 3)` -> `#f`，`(list? (car s))` -> `#f`（因为 `(car s)` 是 `1`）。特别注意 **`(list? nil)` 返回 `#t`**——空列表也是列表。
- **`null?`**：专门用来区分空列表与非空列表，`(null? nil)` -> `#t`，`(null? s)` -> `#f`。它是所有递归列表处理函数的标准基线条件。
- **`list` 过程**：手写多层 `(cons 1 (cons 2 (cons 3 (cons 4 nil))))` 过于繁琐，内置过程 `(list 1 2 3 4)` 接受任意个参数并直接构建 `(1 2 3 4)`。用 `(draw (list 1 2 3 4))` 可以确认，它生成的底层结构与四层嵌套 `cons` 完全一致；因此可以无缝配合 `cdr` 与 `cons` 使用，例如 `(cdr (list 1 2 3 4))` 返回 `(2 3 4)`，再执行 `(cons 0 (cdr (list 1 2 3 4)))` 得到 `(0 2 3 4)`。

![](figures/P027/04_list_predicates_and_list_constructor.png)
[00:05:50–00:07:02](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=350) 读图提示：确认 `(null? nil)` 为 `#t`、`(null? s)` 为 `#f`，并注意 `(draw (list 1 2 3 4))` 绘出的盒指针链与多层 `cons` 完全相同。

---

## 三、符号编程与引用特殊形式（`quote` / `'`）

### 3.1 为什么需要引用：从计算数值到操作符号

[00:07:03–00:10:10](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=423) Lisp 在计算机史上最著名的贡献之一是**符号编程（Symbolic programming）**：不仅把列表当作数字容器，更把符号列表当作结构化对象来表示数学公式、逻辑命题或程序本身。正因如此，Lisp 曾长期作为人工智能、符号求导与自动定理证明的标准语言。

实现符号编程只需语言提供一项核心特性——**引用（Quotation）**。先看没有引用时的局限：

```scheme
(define a 1)
(define b 2)
(list a b)      ; => (1 2)   <-- a 和 b 已被求值替换，结果中看不到符号名
```

默认情况下，符号总是先被求值为它绑定的值。如果希望直接把符号本身作为数据放进列表，就在表达式**前面**加一个单引号 `'`：

```scheme
(list 'a 'b)    ; => (a b)   <-- 两个元素都是符号自身
(list 'a b)     ; => (a 2)   <-- 'a 保留符号 a，未加引号的 b 求值为 2
'(a b c)        ; => (a b c) <-- 对组合式加引号，直接构造符号列表
(car '(a b c))  ; => a
(cdr '(a b c))  ; => (b c)
```

> [!important] 单引号 `'` 是特殊形式 `quote` 的语法简写
> 1. `'expr` 在解析阶段完全等价于 `(quote expr)`，它是一个**特殊形式**，指示解释器**不要对 `expr` 求值，直接把 `expr` 本身作为值返回**。
> 2. 与 Python 字符串的成对引号不同，Scheme 的单引号**只写在被引用表达式的最前方，绝不配对收尾**，且它可以紧贴在更大表达式内部的任意子表达式前（如 `(list 'a b)`）。
> 3. 当单引号作用于带括号的组合式（如 `'(a b c)`）时，会**递归阻止内部所有元素求值**，并直接返回对应的列表结构。

![](figures/P027/05_symbolic_programming_and_quotation.png)
[00:07:03–00:10:10](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=423) 读图提示：从上到下对照 `(list a b)` -> `(1 2)`、`(list 'a 'b)` -> `(a b)` 与 `(list 'a b)` -> `(a 2)`，并读懂右侧灰框中 `'a` 与 `(quote a)` 的等价定义。

### 3.2 未定义符号与嵌套引用列表的精确拆解

[00:10:11–00:12:03](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=611) 在 Web 解释器演示中，主讲人进一步验证了 `quote` 的两条关键边界：

1. **未绑定符号可直接被引用**：在从未定义过 `a` 的环境中，执行 `(list 1 a)` 会因为试图求值 `a` 而触发 `Error: unknown identifier: a`；但执行 `(list 1 'a)` 或 `'(1 a)` 则完全合法，均返回 `(1 a)`——只要不求值，任何合法标识符都可以作为符号值自由传递。
2. **嵌套引用列表与多层 `car`/`cdr` 定位**：对嵌套列表 `'(1 (2 3) 4)`，逐层追踪 `(car (cdr (car (cdr '(1 (2 3) 4)))))` 如何精准取出数字 `3`：
   - 第 1 层 `cdr`：去掉 `1`，得 `((2 3) 4)`；
   - 第 2 层 `car`：取首元素，得子表 `(2 3)`；
   - 第 3 层 `cdr`：去掉 `2`，得单元素列表 `(3)`；
   - 第 4 层 `car`：取首元素，最终得到数字 `3`。
   若将 `1 2 3 4` 全部替换成未定义符号 `a b c d`，这套拆解过程也丝毫不变。

![](figures/P027/06_quoted_nested_lists_and_unbound_symbol.png)
[00:10:11–00:12:03](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=611) 读图提示：对比 `(list 1 'a)` 成功返回 `(1 a)` 与 `(list 1 a)` 抛出 `unknown identifier: a`，并在底部核对四层 `car/cdr` 嵌套从 `'(1 (2 3) 4)` 取出 `3`。

---

## 四、四大内置高阶列表处理过程：`append`、`map`、`filter`、`apply`

[00:12:04–00:15:53](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=724) 与其每次都手写 `cons`/`car`/`cdr` 递归，Scheme 内置了四个高频高阶/列表处理过程。下表汇总了它们的签名与核心语义：

| 过程调用 | 核心作用 | 典型 REPL 输入与输出（设 `s = (1 2)`） |
| --- | --- | --- |
| `(append s t ...)` | 将 2 个或更多列表的所有元素**扁平拼接**进一个新列表 | `(append s s)` -> `(1 2 1 2)`；对比 `(list s s)` -> `((1 2) (1 2))` |
| `(map f s)` | 对 `s` 的**每个元素分别调用 `f`**，收集返回值组成新列表 | `(map even? s)` -> `(#f #t)`；`(map (lambda (x) (* 2 x)) s)` -> `(2 4)` |
| `(filter f s)` | 对 `s` 的每个元素调用谓词 `f`，**只保留结果为真的原元素** | `(filter even? '(5 6 7 8 9))` -> `(6 8)` |
| `(apply f s)` | 把列表 `s` 的元素**拆包作实参列表，只调用 `f` 一次** | `(apply quotient '(10 5))` -> `2`；`(apply + '(1 2 3 4))` -> `10` |

课堂 REPL 演示了两组极易混淆的组合对比：

1. **`append` vs `list`**：`(append s s s s)` 剥去最外层壳，得到 8 元素的 `(1 2 1 2 1 2 1 2)`；`(list s s s s)` 把四个 `s` 原封不动装成元素，得到 4 元素的嵌套表 `((1 2) (1 2) (1 2) (1 2))`。
2. **`filter` 与 `map` 流水线**：面对混合列表 `'(5 (6 7) 8 (9))`，先用 `(filter list? ...)` 筛出其中的子列表 `((6 7) (9))`，再套外层 `(map (lambda (s) (cons 5 s)) ...)` 给每个子列表头部挂上 `5`，一步得到 `((5 6 7) (5 9))`。
3. **`apply` vs `map`（关键辨析）**：为什么 Scheme 不需要像 Python 那样单独提供 `sum` 函数？因为 `+` 本身支持变长参数，`(apply + '(1 2 3 4))` 等价于把列表拆包后执行 `(+ 1 2 3 4)`，返回总和 `10`。如果误写成 `(map + '(1 2 3 4))`，解释器会对每个元素分别执行一次单参 `+`，等价于 `(list (+ 1) (+ 2) (+ 3) (+ 4))`，结果仍是 `(1 2 3 4)`，根本没有求和！

![](figures/P027/07_repl_append_map_filter_apply_demo.png)
[00:12:04–00:15:53](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=724) 读图提示：重点对照底部三行——`(apply + '(1 2 3 4))` 得到总和 `10`，而 `(map + '(1 2 3 4))` 得到未累加的原列表 `(1 2 3 4)`。

---

## 五、综合递归案例：`even-subsets` 的三种演进

### 5.1 问题定义与三路递归分解

[00:15:54–00:18:10](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=954) 课堂后半程用一个综合例题把本讲所有工具融会贯通：**给定整数列表 `s`，返回所有保持原相对顺序、元素之和为偶数的非空子集**。例如：

```scheme
(even-subsets '(3 4 5 7))
; => ((5 7) (4 5 7) (4) (3 7) (3 5) (3 4 7) (3 4 5))
```

注意 `(3 4)` 和为 `7`（奇数）不会出现，空集 `()` 也不算非空子集。按链表结构拆开首元素 `(car s)` 与剩余表 `(cdr s)`，可以自然分出三类互不重叠的偶数和非空子集：

1. **不含首元素**：`(cdr s)` 自身的所有偶数和非空子集；
2. **包含首元素且还含后续元素**：把 `(car s)` 拼在 `(cdr s)` 的某类非空子集之前——若 `(car s)` 为偶数，后面必须配**偶数和**子集（偶 + 偶 = 偶）；若 `(car s)` 为奇数，后面必须配**奇数和**子集（奇 + 奇 = 偶）；
3. **仅含首元素本身**：如果 `(car s)` 本身就是偶数，则单元素子集 `(list (car s))` 也是合法解。

### 5.2 方案一与方案二：互递归实现与 `subset-helper` 抽象

[00:18:11–00:22:56](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=1091) 直接按上述三路分解编写 `even-subsets` 时，第 2 路依赖一个对称过程 `odd-subsets`（求奇数和非空子集），于是形成互递归。写完两个过程后，主讲人发现 `even-subsets` 与 `odd-subsets` 的第 2、3 路代码几乎一字不差，唯一区别在于判断 `(car s)` 时用的是 `even?` 还是 `odd?`：

- 求偶和时：若 `(even? (car s))` 为真，后接 `even-subsets` 并追加单元素；否则后接 `odd-subsets`。
- 求奇和时：若 `(odd? (car s))` 为真，后接 `even-subsets`（奇 + 偶 = 奇）并追加单元素；否则后接 `odd-subsets`（偶 + 奇 = 奇）。

于是只需把判断谓词 `f` 提取为高阶参数，重构出公共辅助过程 `subset-helper`：

```scheme
(define (even-subsets s)
  (if (null? s) nil
      (append (even-subsets (cdr s))
              (subset-helper even? s))))

(define (odd-subsets s)
  (if (null? s) nil
      (append (odd-subsets (cdr s))
              (subset-helper odd? s))))

(define (subset-helper f s)
  (append
    (map (lambda (t) (cons (car s) t))
         (if (f (car s))
             (even-subsets (cdr s))
             (odd-subsets (cdr s))))
    (if (f (car s)) (list (list (car s))) nil)))
```

这段实现中有两处极高价值的细节：
- **双层 `(list (list (car s)))`**：外层 `append` 期望接收的每一个参数都是“装有若干子集的列表”。若只写 `(list (car s))`，例如 `'(4)`，`append` 会把它的外层括号拆掉，直接把裸数字 `4` 塞进结果列表，而非单元素子集 `(4)`；当条件不满足时返回 `nil`（空列表），`(append ... nil)` 正好表示“不追加任何子集”。
- **课堂排错与验证**：主讲人最初误将签名写成 `(define subset-helper f s ...)`（漏给形参列表加括号），解释器立刻报错 `Error: too many operands in form`；补上括号 `(define (subset-helper f s) ...)` 后恢复正常。最后在 REPL 中用 `(map (lambda (s) (apply + s)) (odd-subsets '(3 4 5 7 8)))` 一次性求出全部 16 个奇数和子集的和，输出 `(15 7 13 5 19 11 17 9 11 23 15 15 27 19 7 3)` 全部为奇数，完成了自动化检验。

![](figures/P027/08_even_odd_subsets_mutual_recursion.png)
[00:15:54–00:22:56](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=954) 读图提示：右侧展示提取高阶参数 `f` 后的完整互递归代码，注意 `subset-helper` 最末行 `(list (list (car s)))` 的双层嵌套，左侧 REPL 验证 `(odd-subsets '(3 4 5 7 8))` 输出全部 16 个奇和子集。

### 5.3 方案三：先生成全部非空子集，再 `filter` + `apply +`

[00:22:57–00:24:42](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=1377) 互递归虽然能工作，但逻辑分支较绕，而且 `(even-subsets (cdr s))` 在同一轮调用里被算了多次。课堂末尾给出了一种更符合函数式组合思想的精简版本——先用 `nonempty-subsets` 求出全部非空子集，再用 `filter` 与 `apply +` 一步过滤：

```scheme
;;; 生成 s 的全部非空子集
(define (nonempty-subsets s)
  (if (null? s) nil
      (let ((rest (nonempty-subsets (cdr s))))
        (append rest
                (map (lambda (t) (cons (car s) t)) rest)
                (list (list (car s)))))))

;;; 过滤出元素和为偶数的非空子集
(define (even-subsets s)
  (filter (lambda (s) (even? (apply + s)))
          (nonempty-subsets s)))
```

这版写法集中体现了 P26 与 P27 两讲的合力：
1. 用上一讲的 **`let`** 把递归结果 `(nonempty-subsets (cdr s))` 暂存到局部名称 `rest`，在 `append` 与 `map` 中复用两次，避免指数级重复递归；
2. 把“枚举子集”和“判断和为偶数”彻底解耦，不再需要维护 `odd-subsets` 互递归；
3. 过滤谓词 `(lambda (s) (even? (apply + s)))` 精准结合了 `apply +` 求和与 `even?` 判偶，将全篇知识收束在一行之内。

![](figures/P027/09_nonempty_subsets_filter_apply_solution.png)
[00:22:57–00:24:42](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=1377) 读图提示：重点看两处下划线填空——上方用 `let` 缓存 `(nonempty-subsets (cdr s))` 到 `rest`，下方用 `filter` 搭配 `(lambda (s) (even? (apply + s)))` 完成最终筛选。

---

## 自测

1. **`cons`、`list`、`append` 与 `quote` 辨析**：在未定义任何符号 `x`、`y` 的干净环境中，下面三个表达式分别求值出什么结果？如果某个会报错，请指出报错原因。
   ```scheme
   ;; (1)
   (define a '(1 2))
   (define b '(3 4))
   (list (cons a b) (append a b))

   ;; (2)
   (car (cdr (car '((x y) z))))

   ;; (3)
   (append '(1 2) (list 3))
   ```

2. **`nonempty-subsets` 中的双层 `list`**：在 5.3 节的 `nonempty-subsets` 实现中，如果把最后一行 `(list (list (car s)))` 改写为单层 `(list (car s))`，调用 `(nonempty-subsets '(4 5))` 会发生什么结果？请逐步追踪 `s = '(5)` 与 `s = '(4 5)` 两层调用。

## 参考解答

1. **三个表达式全部合法，求值结果如下：**
   - **(1) `(((1 2) 3 4) (1 2 3 4))`**。`(cons a b)` 把整个列表 `(1 2)` 当作首元素接到 `(3 4)` 头部，构成 3 元素嵌套列表 `((1 2) 3 4)`；`(append a b)` 扁平拼接两个列表的元素，得到 4 元素列表 `(1 2 3 4)`；外层 `list` 将这两个结果打包成 2 元素列表。
   - **(2) `y`**（符号 `y`）。外层单引号阻止内部求值，故未定义的 `x`、`y`、`z` 均不会报错；第一次 `car` 取出子列表 `(x y)`，接着 `cdr` 取出剩余子表 `(y)`，最后 `car` 取出符号 `y`。
   - **(3) `(1 2 3)`**。`(list 3)` 求值为单元素列表 `(3)`，与 `'(1 2)` 经 `append` 拼接后得 `(1 2 3)`。注意不能写成 `(append '(1 2) 3)`，因为 `append` 的每个参数都应当是列表。

2. **结果会被破坏，且在上一层递归的 `cons` 或最终返回格式中出现畸形元素——具体为 `'(5)` 返回 `(5)` 而非 `((5))`，进而导致 `(nonempty-subsets '(4 5))` 崩溃报错。**
   - **逐步追踪**：
     - 当 `s = '(5)` 时，`rest` 为 `nil`。`(append nil (map ... nil) (list 5))` 将 `nil`、`nil` 与 `(5)` 拼接，返回 `(5)`（元素是数字 `5`，而不是单元素列表 `(5)`）。
     - 回到外层 `s = '(4 5)` 时，`rest` 绑定为 `(5)`。接着执行 `(map (lambda (t) (cons 4 t)) '(5))`，`t` 取到的是数字 **`5`** 而非列表 `(5)`！在严格要求第二参数为列表的 Scheme 列表中（如 CS61A 列表约束或后续 `apply +` 对每个子集拆包时），`(cons 4 5)` 形成点对 `(4 . 5)` 而非合法列表，即便放进 `even-subsets` 也会在 `(apply + 5)` 时因 `5` 不是列表直接报错。
   - **核心教训**：`nonempty-subsets` 的返回值类型是“**列表的列表**”，因此传给 `append` 的三个参数都必须是“装有子集的列表”，单元素子集 `(list (car s))` 必须再套一层 `list` 变成 `((car s))`。
