# P031 · channel与range

[课程目录](课程目录.md) · 刘丹冰 Aceld · [原片](https://www.bilibili.com/video/BV1gf4y1r79E/?p=31) · BV1gf4y1r79E 分集 31  
8小时转职Golang工程师(如果你想低成本学习Go语言)  
实长 127.454104 秒（画面 127.366 秒，原声 127.454104 秒） · 同讲原声本地 Whisper small 转写，结合画面校读 · 2026-12-27 · `figures/P031/`

老师把一整段带 ok 判断的循环换成了 `for data := range c`。屏幕上少了 break，程序却仍在 4 之后停下。是谁告诉它已经没有第六个值？如果两次发送之间隔了很久，它会不会提前结束？

![原视频封面](figures/P031/cover.png)

## 一、把手写的接收和判断收进循环头

**原课 · [00:00:12–00:00:41](https://www.bilibili.com/video/BV1gf4y1r79E/?p=31&t=12)**　main 负责逐个打印，另一条 goroutine 发送 0 到 4。接收方不知道有几项，它只约定“有实际消息就处理，确认没有后续消息才退出”。先看原有的长写法。

```go
    for {
        if data, ok := <-c; ok {
            fmt.Println(data)
        } else {
            break
        }
    }
```

![老师准备改写的接收循环，上方close暂时还在发送循环内](figures/P031/before.png)

[00:00:24–00:00:41](https://www.bilibili.com/video/BV1gf4y1r79E/?p=31&t=24) · 这里截的是改写之前的编辑状态。请先看下半部分。分号左边完成一次接收，右边才有 ok 可判断。上方 `close(c)` 的位置沿用了上次的错误示范，老师稍后会修正。不要直接照这张图运行。

**原课 · [00:00:41–00:01:32](https://www.bilibili.com/video/BV1gf4y1r79E/?p=31&t=41)**　老师用块注释保留原循环，另写一个 range 循环。用下面的完整版本复现。把代码存成 `test4_channel.go`，在同一目录执行 `go run test4_channel.go`。只用 Go 标准库。

```go
package main

import "fmt"

func main() {
    c := make(chan int)
    go func() {
        for i := 0; i < 5; i++ {
            c <- i
        }
        close(c)
    }()

    for data := range c {
        fmt.Println(data)
    }
    fmt.Println("Main Finished..")
}
```

![旧循环整段已注释，发送结束后关闭，接收改用range](figures/P031/after.png)

[00:01:31–00:01:46](https://www.bilibili.com/video/BV1gf4y1r79E/?p=31&t=91) · 一共改了两处。第 14 行的关闭移到发送循环之后，仍留在匿名函数里。第 29 行开始用 range 接收。若想比较两种写法，把短循环整体换回本章开头的长循环。把它们前后都留着运行，第一段就会把数据全部取走，第二段没有东西可打印。

| 此刻 c 的情况 | 手写循环 | range 循环 |
|---|---|---|
| 收到一次实际发送 | ok 为 true，打印 data | 把这个值给 data，执行一次循环体 |
| 暂时为空，尚未关闭，也没人发送 | 停在 `<-c`，还拿不到 ok | 等待下一次接收，不进入循环体 |
| 已关闭，仍有排队的值 | 还能收到值，ok 为 true | 继续处理剩余消息 |
| 已关闭且已取空 | ok 为 false，执行 break | 自然结束，不再执行循环体 |

**补充说明**　对这里保持不变的 c，两种写法处理相同的消息。channel 的 range 每次得到的是一个元素，没有额外的下标。照搬切片写法 `for _, data := range c`，本机编译器会报告只允许一个迭代变量。若要编号，在循环外准备计数器，在每次进入循环体后加一。规则见 [Go 规范的 range 子句](https://go.dev/ref/spec#For_range)。

### 自测

把循环体改成 `fmt.Println(data, data)`，发送端仍然只发五次。会执行十次接收吗？若改成 `fmt.Println(data, <-c)`，变化在哪里？

### 参考解答

打印两遍 data 只是读两次同一个局部变量，循环体执行五次。range 还会尝试接收一次来判断结束。显式写 `<-c` 会额外取走一条消息，因此这次循环体只进入三次，输出 `0 1`、`2 3`、`4 0`。最后那个 0 是显式接收从已关闭且取空的 int 通道得到的零值。range 自己不会把这个零值送入下一轮。

### 本章小结

range 把接收、区分真实值与结束、决定是否继续三步放到了一起。循环体里的额外接收仍会消费消息。

## 二、五次打印之后，靠什么走到结束语

**原课 · [00:01:32–00:01:55](https://www.bilibili.com/video/BV1gf4y1r79E/?p=31&t=92)**　运行前老师专门把 close 移出了循环。拿纸分别跟踪发送方和接收方，先画出正常路径，再试两个错误位置。

![终端依次输出0到4，随后打印Main Finished](figures/P031/result.png)

[00:01:43–00:01:54](https://www.bilibili.com/video/BV1gf4y1r79E/?p=31&t=103) · **本机实测**　Go 1.27.4 下长写法和短写法都依次输出 0、1、2、3、4 和 `Main Finished..`。执行过程可以分成三段。

1. main 可能先走到 range。即便此时 `len(c)` 为 0，它也会等待。发送者送来的第一个 0 是消息，必须处理。
2. 每次发送与接收配对后，main 打印已经取到的 data。对无缓冲通道，发送者可以在交付 4 后关闭 c，此时 main 甚至可能还没打印 4。已经交给 data 的值仍然存在。
3. main 再尝试接收，发现已关闭且没有待取的值，才走到循环外的结束语。

**故障复现**　仅移除 close，五行数字仍然出现。发送函数返回后没人继续发，range 也等不到关闭，独立程序报告 `deadlock`。若把 close 移进发送循环，第一次发 0 就关闭，下一轮发送 1 会触发 `send on closed channel`。range 只负责接收，不能替发送者修复这两个错误。

### 自测

有同学为了“保证一定会关”，在 main 进入 range 以前写 `defer close(c)`，同时删除发送者里的 close。对于课堂的五次发送，为什么这仍然不能保证结束？

### 参考解答

这条 defer 要等 main 返回才运行。main 想返回又必须先结束 range，range 想自然结束又在等关闭，形成循环等待。由知道最后一次发送何时完成的那一方关闭。若改为在发送者匿名函数开头登记同一条 defer，它就会在该函数返回时生效。

### 本章小结

退出条件是通道已关闭并且值已取尽。暂时没有值、发送函数返回、main 登记了一个退出动作，分别都不能单独满足它。

## 总结与延伸

**原课回顾 · [00:01:47–00:02:02](https://www.bilibili.com/video/BV1gf4y1r79E/?p=31&t=107)**　老师运行改写后的代码，回到导图。range 适合依次接收一条通道直到自然结束。要同时等待不同的通信事件，课堂接下来会换一个问题。

### 综合应用

消息箱里按顺序放了“甲”、空字符串、“乙”。发送者已经关闭通道。统计一共收了多少条消息，其中几条为空。若看到空字符串就退出，会错在哪里？

### 参考解答

**补充实验**　将下段保存成 `main.go`，运行 `go run main.go`。容量为 3，能先放下全部消息再读取。

```go
package main

import "fmt"

func main() {
    inbox := make(chan string, 3)
    inbox <- "甲"
    inbox <- ""
    inbox <- "乙"
    close(inbox)

    count, blanks := 0, 0
    for text := range inbox {
        count++
        if text == "" {
            blanks++
        }
    }
    fmt.Println(count, blanks)
}
```

本机结果为 `3 1`。空字符串是第二条真实消息，提前退出会漏掉后面的“乙”。如果删掉三次发送但保留关闭，循环体一次也不进，结果为 `0 0`。能否继续由接收状态决定，业务内容由循环体判断。

### 回查导航

- [00:00:12–00:00:41](https://www.bilibili.com/video/BV1gf4y1r79E/?p=31&t=12)　识别需要替换的接收循环
- [00:00:41–00:01:32](https://www.bilibili.com/video/BV1gf4y1r79E/?p=31&t=41)　写 range，解释为什么空时等待
- [00:01:32–00:01:46](https://www.bilibili.com/video/BV1gf4y1r79E/?p=31&t=92)　修正 close 的位置
- [00:01:46–00:02:02](https://www.bilibili.com/video/BV1gf4y1r79E/?p=31&t=106)　运行与回到导图

