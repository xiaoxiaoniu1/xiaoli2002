# 约 200 行实现 Coding Agent

[原片](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2) · BV1WWH56zEQt · P2 英文原声（中英双语字幕） · 44 分 30.32 秒  
斯坦福 CS146S｜如何用约 200 行代码实现 Claude Code · 英文 Whisper 字幕，结合原声、片内字幕和代码画面校订 · 2026-12-26 · 配图 `frames-052/`

[课程目录](../../课程目录.md) · [第 1 周课堂笔记](../../每周笔记/01%20Coding%20Agent%20的内部机制.md) · [讲师原演示](https://www.youtube.com/watch?v=s7ZzkdvCMDY) · [课程表](https://themodernsoftware.dev/#schedule)

![原视频封面](frames-052/bili-052.jpg)

用户给已有的 `hello.py` 加一个乘法函数。模型明明刚写过这个文件，怎么又要先读一遍？更奇怪的是，终端连续显示两次 `Assistant: tool: …`，中间没有人打字。**是谁让它继续，谁把新代码写上磁盘，谁决定该停了？**

先分清三件事。**模型**读消息，生成文本。**宿主**是运行在电脑上的 Python 程序，保存历史、解释文本、调用函数。**工具**是宿主允许调用的具体函数，只有执行它才能看到或改变当前文件。下面把“模型回复”“宿主记账”“文件状态”分开追。只需认得 Python 的列表、字典、循环和函数。JSON 是这里传递字典的文本形式，键和字符串用双引号。

Mihail Eric 把 CS146S 课堂练习重新录了一遍。起点已有约六七十行骨架，预计再写约一百到一百五十行，结尾入口在第 207–208 行。这里的“约 200 行”指对话式读写代码的核心。课堂类比了 Claude Code、Cursor 和 Warp，未展示这些产品的内部源码。[00:00:00–00:01:48](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=0)、[00:06:02–00:06:42](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=362)

## 1　为什么同一个程序要写两层循环

### 从入口走到第一次等待

在项目根目录运行 `week2/coding_agent_from_scratch_lecture.py`。录像中的编辑器显示 Python 3.12.11。文件顶层先加载环境、用 `OPENAI_API_KEY` 初始化模型客户端，再定义工具、注册表与循环。`if __name__ == "__main__"` 成立时调用 `run_coding_agent_loop()`。放在 `week2/` 里的脚本，工作目录仍可以是它的上一级。这一点稍后决定了 `hello.py` 写到哪里。[00:01:48–00:02:49](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=108)、[00:05:47–00:06:19](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=347)

讲师先打印 `get_full_system_prompt()` 方便核对，再用它的返回值建立 `conversation`。一条消息有两个字段，`role` 是发给模型的身份标记，`content` 是文字。启动时列表只有系统说明，不会因为打印过一次就增加到两条。终端颜色只是给人看的。[00:06:42–00:08:11](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=402)

![调试中的第一个入口与两层循环](frames-052/outer-inner.png)
[00:08:53–00:09:22](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=533)　从底部入口往上读。外层第 73 行等待键盘，内层第 82 行直接把整个列表交给模型。此时还没写处理回复的分支。

外层只在 `input` 周围捕获 `KeyboardInterrupt` 与 `EOFError`。用户输入后先 `strip()`，以 `user` 身份追加。内层每走一遍就请求一次模型。下面合并了录像里两段重复的打印和追加操作，保留原片中的角色、缩进和两个退出点。`dispatch` 代指下一节展开的三个分支。这是读代码用的重建，末尾另有可独立运行的实验。[00:08:11–00:11:03](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=491)、[00:11:04–00:14:57](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=664)

```python
history = [{"role": "system", "content": get_full_system_prompt()}]
while True:
    try:
        question = input("You: ")
    except (KeyboardInterrupt, EOFError):
        break                                # 退出外层，函数结束
    history.append({"role": "user", "content": question.strip()})
    while True:
        answer = execute_llm_call(history)
        calls = extract_tool_invocations(answer)
        print("Assistant:", answer)
        history.append({"role": "system", "content": answer})
        if not calls:
            break                            # 只退出内层，回到 You
        for name, args in calls:
            resp = dispatch(name, args)
        history.append({"role": "user",
                        "content": f"tool_result({json.dumps(resp)})"})
```

> [!important] 认清屏幕和请求中的两个身份
> 讲师在 [00:10:30–00:10:41](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=630) 说的是 `system`，两个分支的代码也这样写。那行文字虽然打印成 `Assistant:`，进入历史时仍标为 `system`。工具结果由宿主提供，标为 `user`。所以仅按 `user` 条数统计人类发言会多算。若另做实现，宜分别记录系统指令、模型生成、用户原话与工具数据，避免把模型自己的建议抬成系统要求。

### 先证明能聊天，再让工具动起来

第一版 `get_full_system_prompt` 从 `pass` 改成返回空字符串。前者隐式返回 `None`，不能充当这里需要的提示文本。解析函数仍然是空壳，返回的 `None` 使 `if not calls` 成立，正好能单独测试聊天路径。录像中的请求用 `chat.completions.create`，`model="gpt-5"`、`messages=conversation`、`max_completion_tokens=2000`，取回 `choices[0].message.content`。2000 约束单次生成，不会替循环计数。[00:14:57–00:16:49](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=897)

现场输入 `hello there`。请求发出时历史是“系统说明、用户问候”两条。返回 `Hi! How can I help you today?` 后变成三条。终端再次出现 `You:`，说明这次输入已经处理完，程序还活着。此时三种工具的分支至多会打印 `… CALLED`，还不能读写任何文件。[00:16:49–00:17:25](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=1009)

|所处位置|发生什么|下一步|
|---|---|---|
|等人输入|空格加回车|去空格后提交空字符串，仍会请求模型|
|等人输入|Ctrl-C，或空行上 Ctrl-D 触发 EOF|外层退出，不追加新消息|
|等模型回答|没有解析出调用|保留回复，跳出内层|
|等模型回答|有调用且执行成功|追加结果，自动再问一次模型|
|正在调模型或执行工具|发生异常|不能指望包住 `input` 的处理器接住它|

### 自测

新进程中，用户先问好，再提一个需要两次工具调用的问题。假设第二问的两次调用分属两次模型回复，随后模型给出普通答案。此时在空提示符按 Ctrl-D。一共请求了几次模型？最后有几条历史？若每次模型都继续要求读同一个文件呢？

### 参考解答

第一问请求一次，历史由 1 变成 3。第二问加人类输入后为 4，两次“请求工具、回填结果”分别增至 6、8，最后普通回答增至 9。共请求四次，EOF 没有贡献消息。若算成三次，多半漏掉了工具返回后那次生成最终答案的请求。若一直要求读文件，内层就不返回输入点，录屏代码没有轮数上限。诊断时同时记录模型请求次数和 `You:` 出现次数。

### 本章小结

外层决定何时收下一条人的输入，内层决定本轮还需不需要行动。`break` 的含义取决于它所在的循环。想知道下一次请求为何发生，先查上一次回复被解析成了什么。

## 2　怎样让一句回复变成一次函数调用

### 先把函数说明送到模型面前

宿主知道 `TOOL_REGISTRY["read_file"]` 指向 `read_file_tool`，模型只能看到本次请求带去的文字。只在本地定义函数，模型就缺少可靠的参数约定。课堂让同一张注册表承担两件事，启动时生成说明，调用时按名找函数。[00:04:55–00:06:02](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=295)、[00:20:23–00:23:59](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=1223)

1. `get_tool_str_representation(tool_name)` 查出函数，把名称、`tool.__doc__` 中的用途与参数说明、`inspect.signature(tool)` 提取的签名拼在一起。签名能给出 `filename: str`，却解释不了“返回全文还是只返回前几行”。
2. `get_full_system_prompt()` 遍历注册表，用 `TOOL` 和等号分隔各块，尾部分隔用了 15 个等号。将累积字符串填到 `SYSTEM_PROMPT.format(tool_list_str=tool_str_repr)`。分隔线可以换，名字和参数必须与执行端一致。
3. 说明要求需要行动时只输出一行 `tool: TOOL_NAME({JSON_ARGS})`，用紧凑双引号 JSON，不附解释。见到 `tool_result(...)` 继续完成任务，无需工具则正常回答。这里的大括号表示实际 JSON 对象，别把 `JSON_ARGS` 原样发送。[00:17:25–00:20:23](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=1045)

![终端里三种工具在开发过程中的实际描述](frames-052/prompt-tools.png)
[00:32:13–00:32:41](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=1933)　此时只有 `read_file` 写了用途、参数和返回值。另两项虽然已有签名，`Description` 仍是 `None`。这解释了为什么要打印模型实际拿到的说明。

讲师一度误开调试会话，回到终端重新运行才继续检查提示。分辨这种情况的办法是先找完整工具说明和输入提示符，再判断模型有没有响应。工具出现在列表里，只说明它被介绍过。能不能用，还要查分派处有没有从打印占位改成调用。[00:30:56–00:32:13](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=1856)

### 把调用拆到能手算

以录像实际请求 `tool: read_file({"filename":"week2/test_file.py"})` 为例。模型返回一串字符，Python 不能直接把这一串当函数执行。课堂的 `extract_tool_invocations` 做以下转换。[00:23:59–00:27:49](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=1439)

|动作|留下的内容|
|---|---|
|逐行 `strip`，只接受以小写 `tool:` 开头的行|`tool: read_file({"filename":"week2/test_file.py"})`|
|去掉前缀和两端空白|`read_file({"filename":"week2/test_file.py"})`|
|只按第一个 `(` 切一次|名称 `read_file`，余串 `{"filename":"week2/test_file.py"})`|
|检查末字符是 `)`，去掉这个字符|`{"filename":"week2/test_file.py"}`|
|`json.loads` 解码，再把二元组加入列表|`[("read_file", {"filename": "week2/test_file.py"})]`|

![行解析器的首个左括号与最后一个右括号](frames-052/parse-lines.png)
[00:27:19–00:27:49](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=1639)　`split("(", 1)` 让文件名中额外的括号留在参数内。讲师先口误说开括号，随后改为闭括号，代码也用 `endswith(")")`。

解析异常时课堂代码宽泛地捕获 `Exception` 后跳过本行。若只有一行且 JSON 用了单引号，结果就是空列表。此时程序会把格式错误当成无需行动，打印看似像命令的回复，直接回到输入点。相反，`tool: unknown({})` 可以成功解析，却会在 `TOOL_REGISTRY[name]` 处找不到键。讲师提到可加兜底，因时间略过。即便参数写成 `[]` 能解出合法 JSON，列表也没有后续所需的 `.get`。**解析成功、名字存在、参数可用、执行成功是四个检查点。** [00:12:29–00:13:49](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=749)

### 一次回复里有两个请求会怎样

![最终脚本中 for、回填以及主入口的实际缩进](frames-052/dispatch.png)
[00:41:07–00:41:39](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2467)　比较第 189 行与第 201 行的左边界。`resp` 每轮重新赋值，而 `conversation.append` 在 `for` 结束后才执行一次。底部第 207–208 行是最终入口。

**补充推演**　若模型违背单行约定，先输出一行列目录，再输出一行读文件，两行都有效，循环先列再读。第一次的返回值被第二次覆盖，模型只收到读文件结果。若第一步产生了写入，覆盖变量也不会撤销写入。需要逐步依赖时，应当拆成“列目录 → 把目录交给模型 → 模型挑文件 → 读文件”。仅把两行指令一起发出，第二行就无法根据刚列出的内容临时决定文件名。若设计上只准一次调用，可在执行前检查调用数，明确拒绝多条。

### 自测

下面是同一条回复里的三行。假设两个目标都存在。宿主会执行几次，回填哪一份？若把第三行结尾改成 `) OK` 呢？

```text
我先看看。
tool: list_files({"path":"week2/"})
tool: read_file({"filename":"week2/a(1).py"})
```

### 参考解答

解释行不匹配前缀，后两行均匹配。首个左括号后的内容完整保留，文件名中的括号不会破坏 JSON。先列后读，回填一次，含 `a(1).py` 的全文。加 ` OK` 后整行不再以右括号结尾，跳过第三行，只列目录。若输出与预期不同，先打印解析所得的列表，再数追加的 `tool_result`，两处数字可以不同。

### 本章小结

提示词表达期望，解析器决定实际接受什么，循环缩进决定哪些结果可见。把输出格式写得再清楚，也要考虑合法 JSON 携带了未知工具名或缺失参数的情况。


## 3　问文件内容和问目录内容，差别在哪

### 文件名已知，取回可以核对的全文

`resolve_abs_path` 先展开用户目录符号。若输入仍是相对路径，就把它接到 `Path.cwd()` 下再解析。以 `<项目>` 代表本次运行的工作目录，`week2/test_file.py` 指向 `<项目>/week2/test_file.py`。若先进入 `week2` 再传同一参数，就会多拼一层 `week2`。绝对路径只是定位结果，这个函数没有把访问范围限制在项目中。[00:02:31–00:02:49](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=151)

讲师给 `read_file_tool(filename)` 写明返回全文，打印解析后的路径，用 `open(str(full_path), "r")` 打开再 `read()`（这一处没有显式指定编码），最后返回包含 `file_path` 和 `content` 的字典。回到循环，把 `READ FILE CALLED` 改成真正执行 `tool(args.get("filename", "."))`。漏传 `filename` 会令程序尝试把当前目录当成文件打开。[00:28:07–00:30:56](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=1687)

现在问 `what's in week2/test_file.py`。终端先有模型发的单行请求，再有宿主打印的工具名与参数、绝对路径，最后才是模型对源码的回答。讲师单击编辑器中的原文件核对，两行内容如下。[00:32:13–00:33:26](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=1933)

```python
if __name__ == "__main__":
    print("THIS WORKS!")
```

在这里需要区分两种“输出”。读文件拿到的是上面两行源文本，直接执行这个脚本才会打印 `THIS WORKS!`。本段展示了前者。前面的 `if` 是直接运行时的入口判断，导入该模块时不满足这个条件。这个区别会在 `hello.py` 上再次出现。

### 文件名未知，先查可选项

`list_files_tool(path)` 同样先定位路径，再用 `full_path.iterdir()` 只遍历直接子项。对每项记 `filename=item.name`，`item.is_file()` 为真则标 `file`，否则按演示简化标为 `dir`。最终返回的字典包含目录 `path` 和条目列表 `files`。模型可以据此选择候选文件，仍不知道文件正文。[00:33:31–00:35:28](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2011)

讲师写完函数后想直接试，随即想起还要把它接到主循环。口头提到 edit，画面实际改的是 `list_files` 分支，读的是 `args.get("path", ".")`。重跑后问 `what's in the week2/`。[00:35:28–00:36:08](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2128)

![列目录请求、解析出的 path 与模型列出的五项](frames-052/entries.png)
[00:36:08–00:36:18](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2168)　同一次请求里能看到字符串形式的 `tool: list_files` 和解码后的字典。下方五项是模型据结果给人的回答。

五项依次是 `modern_software_developer_mcp.py`、`coding_agent_from_scratch.py`、`coding_agent_from_scratch_lecture.py`、`.env`、`test_file.py`。课堂没有接着执行读文件，只提出可以再打开其中一个，构成两步交互。文件名列表已经暴露了 `.env` 的存在，做练习时只用自己准备的测试文件。[00:36:18–00:36:32](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2178)

> [!note] 补充示例 · 为什么回传绝对路径有用
> 若列出的条目只有 `test_file.py`，下一次用裸文件名读取会从进程工作目录查找。应组合“刚返回的目录路径”和“条目名”，或者传入带目录前缀的相对路径。定位错误时先核对打印出来的路径，换模型不会改变工作目录。

### 自测

假设从项目根目录启动，根目录有同名 `test_file.py`，里面是 `print("ROOT")`。用户要找的是 `week2/` 下的版本。成功列目录后，模型用 `{"filename":"test_file.py"}` 读取。会报错吗？如何从结果中证伪“读对了”？

### 参考解答

若当前目录是项目根，读操作会成功，返回根文件和 `ROOT` 那行源码。`file_path` 的尾部少了 `week2/`。用 `{"filename":"week2/test_file.py"}` 再读，检查路径和入口判断两项。若只看有没有异常，就会把成功读取其他文件误当任务完成。

### 本章小结

目录工具缩小选择范围，读取工具提供内容。两步之间要传对路径。遇到两个同名文件，先验证读的是哪一个，再解释读到了什么。

## 4　从创建 hello.py 到保留原代码加上乘法

### 先读懂写入规则

只给一个新字符串，程序无法知道应当覆盖全文，还是改其中一处。课堂让调用者给出 `path`、`old_str`、`new_str`。空旧串承担整份写入的特殊含义，非空旧串同时提供定位条件。[00:36:32–00:38:27](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2192)

![空串写入、未命中返回、只替换第一次的三个分支](frames-052/edit.png)
[00:40:18–00:40:58](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2418)　先看上方直接写入后的 `return`，再看中间的 `find` 和下方 `replace` 的最后一个实参 `1`。三条路互斥。

|给定条件|宿主做什么|返回字典的 `action`|
|---|---|---|
|`old_str == ""`|直接用 UTF-8 写入 `new_str`，文件已存在也会覆盖|`created_file`|
|旧串非空、文件能读，但 `find` 得到 `-1`|返回路径和失败原因，不写盘|`old_str not found`|
|旧串非空且找到|`original.replace(old_str, new_str, 1)` 后写回|`edited`|

第二条以“原文件可读”为前提。若文件根本不存在，读取就先失败。讲师提过可以再询问用户要替换哪一段，或做其他恢复，这份实现只交回状态，后续要看模型如何回答。[00:38:27–00:40:18](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2307)

> [!warning] 缺参数可能进入完全不同的分支
> 画面中的分派对 `old_str` 和 `new_str` 都用空字符串作默认值。若只给已存在文件的路径，两个缺失值会触发整份写空，返回值甚至仍是 `created_file`。补充建议是在调用前检查键是否存在，将新建、覆盖和局部替换分开确认，先在内存副本看差异。不要把本讲原型直接接到日常工作目录。

### 第一问只写一次，第二问先读再写

终端重新运行程序，要求创建 `hello.py` 实现 hello world。模型提交的 `old_str` 为空，`new_str` 是 `print("hello world")` 加一个换行符。JSON 字符串里的 `\"` 和 `\n` 在解码后分别成为引号和真实换行。[00:41:39–00:42:10](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2499)

![创建 hello.py 的输入、模型请求、宿主解析和完成回复](frames-052/create.png)
[00:42:10–00:42:26](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2530)　两行都提到 `edit_file`，第一行是模型发的请求，下一行是宿主打印的解析结果。对应一次写入。接下来显示的 `python hello.py` 是运行建议，画面没有执行这条命令。

用户接着要求添加一个能将两个数相乘的函数。若沿用空串写入、只传函数体，原来的打印语句就会消失。实际轨迹先取回文件内容，再把原打印行连同换行作为旧串。新串里保留原行，空两行，追加函数。读取为这次替换提供了精确的旧文本。即便模型记得上一次写了什么，磁盘也可能在两问之间被别人改过。

![第二问中连续出现 read_file、edit_file 与普通回复](frames-052/calls.png)
[00:42:45–00:43:10](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2565)　灰条遮去了本地绝对路径。两次工具请求各有一行调试输出。最后出现普通回答与用法建议，状态才回到等人输入。

![编辑器里保留了第一行打印，第四行起定义乘法](frames-052/multiply.png)
[00:42:55–00:43:15](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2575)　第 1 行仍在顶层，第 4 行定义 `multiply(a, b)`，第 6 行返回 `a * b`。这是编辑后实际可见的代码。

下面按录像的控制流手推同一个进程内的历史长度。只计算送给模型的消息，不计算调试打印。`S` 表示录屏中的 `system`，`U` 表示 `user`。长度是据代码复算，终端没有打印这些计数。

|刚完成的动作|新消息|历史长度|文件和下一步|
|---|---|---:|---|
|初始化|S 说明|1|等第一问|
|要求创建|U 输入|2|模型第 1 次看历史|
|模型发创建请求，宿主执行并回填|S 调用、U 结果|4|有打印行，模型第 2 次看历史|
|回答已创建|S 普通回答|5|退出内层，等第二问|
|要求加乘法|U 输入|6|模型第 3 次看历史|
|读取当前文件|S 调用、U 结果|8|磁盘不变，模型第 4 次得到旧文|
|替换第一处|S 调用、U 结果|10|文件已有乘法，模型第 5 次看历史|
|回答已添加|S 普通回答|11|退出内层，进程仍可接新任务|

这里有五次模型请求、三次本地工具执行，其中两次写、一次读。录屏展示的是两轮对话，末尾没有演示主动退出进程。若此时回到空输入点再送 EOF，历史会停在 11。[00:42:25–00:43:24](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2545)

### 自测

已存在的文件内容为 `A A`。依次使用旧串与新串 `("A","B")`、`("C","D")`、`("","E")`。写出每步内容和动作。若最后一步换成 `("A","")` 呢？另外，在新进程首次导入录像中的 `hello.py` 并打印 `multiply(3,4)`，标准输出有几行？

### 参考解答

第一次只改首处，得到 `B A` 和 `edited`。第二次原样保留 `B A`，动作是 `old_str not found`。第三次直接覆盖为 `E`，动作仍为 `created_file`。替代的第三步删掉剩下的 `A`，留下 `"B "`，末尾的空格还在，动作是 `edited`。检查时用 `repr` 才不易漏掉空格。

导入时顶层代码先打印 `hello world`，再打印乘积 `12`，共两行。终端给出用法并提醒导入副作用，课堂没有跑乘法测试。想让导入安静，可把打印移到上一节所见的 `if __name__ == "__main__":` 下，函数定义保留在外面。直接运行和导入各测一次。

### 本章小结

读到的旧文决定了替换条件，写入后要验证结果。返回 `edited` 只能确认走过替换分支。是否保留其他行为、导入时有没有多余输出，要检查文件并实际运行。

## 总结与延伸

讲师在 [00:43:15–00:44:30](https://www.bilibili.com/video/BV1WWH56zEQt/?p=2&t=2595) 回到第 207–208 行，强调用普通循环、文本解析和少量工具就能从对话走到代码修改，并指向 [课程材料](https://themodernsoftware.dev/)。本讲最值得带走的检查方法是把“模型要求做什么、宿主实际做了什么、下一轮得到了什么证据”逐项对齐。下面把这三件事分别打印出来。

### 补充实验｜断网也能单步复现两问

把下面整段保存为 `replay.py`，用 `python3 replay.py` 运行。只用 Python 3 标准库。用预先写好的五条回复替代在线模型，文件保存在字典里，外层用两个固定输入代替键盘。将原来捕获所有异常的解析器收窄到处理拆分与 JSON 解码的 `ValueError`，工具要求传齐参数。保留单行解析、最后一次结果回填和两层控制流，省去颜色、路径展开、文件说明字符串和列目录分支。这个实验验证宿主逻辑，不衡量模型生成正确调用的概率。

```python
import json

def parse(text):
    calls = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("tool:"):
            continue
        try:
            name, rest = line[5:].strip().split("(", 1)
            if rest.endswith(")"):
                calls.append((name, json.loads(rest[:-1].strip())))
        except ValueError:
            continue
    return calls

def edit(files, path, old_str, new_str):
    if old_str == "":
        files[path] = new_str
        return "created_file"
    if old_str not in files[path]:
        return "old_str not found"
    files[path] = files[path].replace(old_str, new_str, 1)
    return "edited"

def call(name, **args):
    return f"tool: {name}({json.dumps(args, separators=(',', ':'))})"

line = 'print("hello world")\n'
body = line + '\n\ndef multiply(a, b):\n    return a * b\n'
answers = iter([
    call("edit_file", path="hello.py", old_str="", new_str=line),
    "已创建",
    call("read_file", filename="hello.py"),
    call("edit_file", path="hello.py", old_str=line, new_str=body),
    "已添加乘法",
])
files = {}
history = [("system", "按单行协议调用工具")]
for question in ["创建 hello.py", "加乘法"]:
    history.append(("user", question))
    while True:
        print("请求前", len(history))
        answer = next(answers)
        history.append(("system", answer))
        calls = parse(answer)
        if not calls:
            print(answer, len(history))
            break
        for name, args in calls:
            if name == "read_file":
                path = args["filename"]
                result = {"file_path": path, "content": files[path]}
            elif name == "edit_file":
                result = {"path": args["path"], "action": edit(files, **args)}
            else:
                raise KeyError(name)
            print(name, result)
        history.append(("user", f"tool_result({json.dumps(result)})"))
assert files["hello.py"] == body and len(history) == 11
print(files["hello.py"])
```

**本地复算**　请求前的长度依次是 `2、4、6、8、10`，两个普通回答后是 `5、11`。动作顺序为 `created_file`、读回一行、`edited`。另按屏幕补回函数文档字符串，在临时目录用两个独立进程导入测试。`multiply(3, 4)` 与 `multiply(6, 7)` 分别得到 12 和 42，两个进程都先输出了 `hello world`。这是对画面代码的本地重建实测。

### 综合应用｜工具都跑了，为什么还得重读

从新进程开始，用户只输入一次，要求列出 `week2/` 并解释其中的 `test_file.py`。模型第一条回复把 `read_file` 写在第一行、`list_files` 写在第二行，参数正确，文件可读，两个工具都成功。第二条回复重新单独读同一文件，第三条回复正常解释，随后在输入点收到 EOF。列出每次模型请求前的历史长度、收到的证据、最终长度和退出路径。若第一条回复交换两行，哪些结论会变？

### 参考解答

首次请求前为 2。第一条回复作为一个整体记一条消息，虽然先读后列，回填只有最后的目录，第二次请求前为 4，模型没有拿到源码。重读后第三次请求前为 6，这次才有文件内容。普通解释把历史推到 7，内层退出，EOF 再使外层退出。三次请求、三次本地调用、两条工具结果。交换两行后第一次回填变成全文，缺的是目录。若仍按题设重读，所有计数不变，模型仍没得到完整目录。要让两种证据都进入历史，应让它先单独列，再依据结果读取，最后作答。

### 对应第 1 周作业与工程练习

[查看 A1](https://github.com/mihail911/modern-software-dev-assignments/blob/f4f9d18834e1cd2f6d011c8931cf2ad50bcb0079/week1/assignment.md)。分析另一段会话时，先只记录各次模型请求之前的消息数，再用工具执行记录解释数字的跳变。若一次增长两条，核实其中一条是否来自宿主，别据此推断有人又发了一条指令。

### 按疑问回查

- 问候后程序还在运行，或工具反复调用停不下来 → [[#1　为什么同一个程序要写两层循环]]。
- 终端打印了调用却没有写文件，或两次调用只收一份结果 → [[#2　怎样让一句回复变成一次函数调用]]。
- 读到了另一个同名文件 → [[#3　问文件内容和问目录内容，差别在哪]]。
- 文件被覆盖、替换失败或导入时多打印一行 → [[#4　从创建 hello.py 到保留原代码加上乘法]]。

