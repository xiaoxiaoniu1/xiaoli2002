# P27 · Scheme 列表

[CS61A 2024 课程目录](课程目录.md) · [原片](https://www.bilibili.com/video/BV1sy411z7nA/?p=27) · Lecture 29 Scheme Lists-en  
`BV1sy411z7nA` · P27 / L29 · CID 1598936444 · 视频轨 1483.099 秒  
依据为原片中英硬字幕、板书与演示的关键画面，按段落标出回看区间。2026-12-28 整理，图解随正文，无外部图片。

同样的两个括号，可能在描述一次调用，也可能在表示列表本身。先判断这一段会不会被求值，再沿着每个数对的两个位置读结构。示例采用 CS61A 的 Scheme 记法，输出按课堂画面和手推给出。

## 首项可以是列表，尾部仍是一条链

[00:00:40–00:05:44](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=40) `cons` 构造一个数对。沿正常列表的第二格不断走，最终到达空表 nil。`car` 取第一格，`cdr` 取第二格。令 `s` 为 `(1 2)`，比较以下两个式子。

```scheme
(define s (cons 1 (cons 2 nil)))
(cons 4 (cons 3 s))
(cons (cons 4 (cons 3 nil)) s)
```

第一行构造的链为 `1 → 2 → nil`。第二行先在链头接 3，再接 4，得到 `(4 3 1 2)`。第三行把 `(4 3)` 整体放在首格，得到 `((4 3) 1 2)`。因此第三行结果连续取两次 car 才到 4。

[00:05:44–00:07:00](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=344) `(cons s (cons s nil))` 显示为 `((1 2) (1 2))`。画图时两处都指向同一个 s。`(null? s)` 检查是否为空，`(list 1 2 3 4)` 则是一次构造多项的简写。

## 怎样保留一个符号

[00:08:16–00:10:48](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=496) 若先定义 a 为 1、b 为 2，`(list a b)` 会得到 `(1 2)`。`'a` 是 `(quote a)` 的简写，要求直接取符号本身。`(list 'a b)` 因而得到 `(a 2)`，`'(a b)` 则把整份结构当数据，里面的 b 也不再查环境。

[00:12:04–00:15:52](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=724) 对 s 使用 `(append s s)` 得 `(1 2 1 2)`，`(list s s)` 得两个子表。`map` 把函数逐项应用，`filter` 只留下判断为真的元素，`apply` 把一个列表拆作某次调用的实参。`(apply + '(1 2 3 4))` 对应 `(+ 1 2 3 4)`，所以结果为 10。

## 枚举非空子集，筛出和为偶数的那些

[00:17:08–00:22:12](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=1028) 课堂第一种思路让奇数和、偶数和两个函数互相调用。若不选首项，只需尾部原目标奇偶性。若选首项，偶数保持目标，奇数交换目标。还要单独检查只有首项的方案，因为递归约定排除了空集。

[00:23:28–00:24:23](https://www.bilibili.com/video/BV1sy411z7nA/?p=27&t=1408) 讨论题把枚举和判断分开。下面按板书填空重建。

```scheme
(define (nonempty-subsets s)
  (if (null? s)
      nil
      (let ((rest (nonempty-subsets (cdr s))))
        (append rest
                (map (lambda (t) (cons (car s) t)) rest)
                (list (list (car s)))))))

(define (even-subsets s)
  (filter (lambda (t) (even? (apply + t)))
          (nonempty-subsets s)))
```

用 `(4 5)` 手推，尾部给 `((5))`，加入首项得到 `((4 5))`，只取 4 得 `((4))`。最外层 list 让 append 收到“一组方案”，少包一层就会把 4 这个整数混进方案列表，后面的 apply 无法拆它。

原例 `(3 4 5 7)` 有 15 个非空选择。用 Python 另按相同分组顺序复算，留下 7 项，与板书一致。

```text
((5 7) (4 5 7) (4) (3 7) (3 5) (3 4 7) (3 4 5))
```

这里按输入位置决定选或不选。若元素值重复，不同位置的选择可能显示成相同的列表。
