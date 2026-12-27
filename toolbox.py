"""Public study guide. Examples only, with no access to personal notes or progress."""
from html import escape

TOOLS = [
    dict(
        key="pair-programming", name="Pair Programming", task="读代码与调试",
        icon="M8 6 2 12l6 6m8-12 6 6-6 6M14 3l-4 18",
        intro="打开要读的代码，选中一个函数或贴出报错。你先做判断，让 AI 一次只给一个提示。",
        repo="https://github.com/ruvnet/ruflo/blob/9c032d260830b225d9c75e995d664b1a8cdfe625/.claude/skills/pair-programming/SKILL.md",
        tip="结对会话需要 ruflo。没有安装时，选「直接对话」就能练习。",
        examples=[
            ("直接对话", "请当我的编程导师。我先解释选中函数的输入、输出和可能失败的条件。一次只问一个问题，等我答完再指出下一处要读的代码。只读，不替我修改。"),
            ("走读源码", "$pair-programming 用导师模式陪我读当前仓库里的重试逻辑。先帮我找到入口，让我预测超时后会走哪个分支，再对照源码验证。一次只给一个提示，不改代码。"),
            ("定位错误", "$pair-programming 我会贴出最小复现和报错。先问我预期结果和实际结果，让我列两个可能原因，再一起选一个能区分它们的测试。等我自己修改。"),
        ]),
    dict(
        key="knowledge-distill", name="knowledge-distill", task="整理个人笔记",
        icon="M4 4q4-2 8 1 4-3 8-1v15q-4-2-8 1-4-3-8-1zM12 5v15",
        intro="合上资料，用自己的话解释刚学的机制。先核对理解，再把关键修正和反例补进同一篇 Obsidian 笔记。",
        tip="「只做预览」不改笔记。「写入笔记」会更新个人知识库。只有实际闭卷回答才记复习进度。",
        examples=[
            ("只做预览", "$knowledge-distill 我刚学了幂等和重试。先让我闭卷复述，再用一个反例检查我的理解。对照原资料和已有笔记，列出需要补充或改正的内容。仅预览，不写入、不排期。"),
            ("写入笔记", "$knowledge-distill 请根据我刚才的复述和纠错，查找同主题笔记，保留原文并补充适用条件、反例和一道自测题。只写入个人知识库，按实际回答安排复习，同一次回答只记一次。"),
            ("复盘实验", "$knowledge-distill 先听我讲一次实验，再对照我提供的代码与记录，区分我的预测、实测结果和仍缺的证据。先给原笔记的修改预览，不把未验证的猜想写成结论。"),
        ]),
    dict(
        key="offerforge", name="OfferForge", task="刷八股与记忆卡",
        icon="M5 5V3h15v14h-2M3 7h14v14H3zM6 11h8m-8 4h5",
        intro="在浏览器里打开 OfferForge，按得分点练标准题。第一次可以先体验演示数据，之后再接入自己的题库。",
        repo="https://github.com/zaughterCoding/OfferForge",
        tip="题库和复习进度保存在你选择的存储位置。可手动评分，AI 判分需要另外配置模型。",
        examples=[
            ("第一次使用", "打开网页版，先用演示数据试一题。准备长期使用时，在「设置 → 存储与同步」连接自己的私有题库。软件源码和个人题库分开存放。"),
            ("每天刷题", "进入「卡片」，先复习到期题，再选「新题首刷」。遮住答案口述，对照得分点检查遗漏，确认评分后提交。下次复习间隔会随得分调整。"),
            ("手机复习", "用手机浏览器打开网页版，连接电脑上已经使用的同一个私有题库，保存并连接。无需再次初始化。可把网页添加到主屏幕，通勤时直接刷卡。"),
        ]),
    dict(
        key="go-agent-recall", name="go-agent-recall", task="闭卷复习与面试",
        icon="M4 4h16a1 1 0 0 1 1 1v12H9l-5 4v-4H3V5a1 1 0 0 1 1-1zM7 9h10M7 13h6",
        intro="让 AI 一次问一道题，等你回答后再纠错。可以复习个人知识库里的到期题，也可以结合当前源码练追问。",
        repo="https://github.com/xiaoxiaoniu1/go-agent-recall",
        tip="到期复习依赖本机个人知识库配置。只想试答时，选「模拟面试」，不写成绩。",
        examples=[
            ("到期复习", "$go-agent-recall 只查个人知识库里今天到期的题，一次一道，先隐藏答案。答完后纠错并追问一次，再更新这次真实复习记录。没有到期题就停，不同步面经。"),
            ("模拟面试", "$go-agent-recall 模拟一次后端面试。围绕“请求超时后能否直接重试”先问一道题，不给提示。等我回答再改变一个条件追问，最后给出遗漏点。只练习，不写入、不排期。"),
            ("源码追问", "$go-agent-recall 先只读核对当前仓库里我已经学过的模块。选一个真实的异常分支，让我解释设计取舍，再追问如何验证。回答前隐藏路径和答案，最后给出源码位置。只练习，不记分。"),
        ]),
]

# Relative usefulness for this workflow, in TOOLS order.
RATINGS = [
    ("读代码与调试", 3, 1, 0, 2),
    ("个人知识整理", 1, 3, 1, 2),
    ("标准八股刷题", 1, 1, 3, 2),
    ("长期间隔复习", 0, 2, 3, 2),
    ("结合源码追问", 2, 2, 1, 3),
    ("项目面试深挖", 2, 2, 1, 3),
    ("手机随时复习", 0, 0, 3, 0),
]


def icon(path):
    return (f'<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="{path}"/></svg>')


def search_entries(root):
    yield dict(id="skills", title="学习工具箱", category="工具箱", section="四种工具怎么选",
               url=f"{root}skills/", text="工具对比 复习安排", summary="读代码、整理笔记、刷卡与模拟面试。")
    for tool in TOOLS:
        yield dict(id=tool["key"], title=tool["name"] + " · " + tool["task"], category="工具箱",
                   section="用法", url=f'{root}skills/#skill-{tool["key"]}',
                   summary=tool["intro"], text=tool["key"] + " " + " ".join(title for title, _ in tool["examples"]))


def tool_panel(tool, first):
    key = tool["key"]
    repo = f'<a href="{tool["repo"]}" target="_blank" rel="noopener">GitHub ↗</a>' if tool.get("repo") else '<small>本地技能</small>'
    tabs, examples = [], []
    for index, (title, text) in enumerate(tool["examples"]):
        tabs.append(f'<button type="button" aria-pressed="{str(index == 0).lower()}">{title}</button>')
        if key == "offerforge":
            action = '<a class="action" href="https://offerlib.pages.dev/" target="_blank" rel="noopener">打开 OfferForge ↗</a>'
        else:
            action = f'''<button type="button" class="action" data-copy>{icon("M9 9h12v12H9zM5 15H3V3h12v2")}
                         <span aria-live="polite">复制提示词</span></button>'''
        examples.append(f'<div class="sample" {"" if index == 0 else "hidden"}><p>{escape(text)}</p>{action}</div>')
    return f'''
      <article data-tool="{key}" {"" if first else "hidden"}>
        <header><h2>{tool["name"]}</h2>{repo}</header>
        <p>{tool["intro"]}</p>
        <div role="group" aria-label="{tool["name"]} 使用场景" class="choices">{''.join(tabs)}</div>
        {''.join(examples)}
        <p class="usage-note">{tool["tip"]}</p>
      </article>'''


def render(root):
    nav, panels, headers, rows = [], [], [], []
    short_names = ["结对编程", "笔记整理", "刷卡", "口述面试"]
    for i, tool in enumerate(TOOLS):
        key = tool["key"]
        nav.append(f'''<a href="#skill-{key}" {"aria-current='true'" if i == 0 else ""}>
          {icon(tool["icon"])}<span><b>{tool["task"]}</b><small>{tool["name"]}</small></span></a>''')
        panels.append(tool_panel(tool, i == 0))
        headers.append(f'<th scope="col"><a href="#skill-{key}"><span>{tool["name"]}</span><span>{short_names[i]}</span></a></th>')
    for label, *values in RATINGS:
        cells = "".join(f'<td><span aria-hidden="true">{"★" * v or "—"}</span>'
                        f'<span class="rating-text">{["不常用", "偶尔使用", "可辅助", "优先使用"][v]}</span></td>'
                        for v in values)
        rows.append(f'<tr><th scope="row">{label}</th>{cells}</tr>')
    return f'''
    <div class="toolbox">
      <header class="tool-intro">
        <div>
          <h1>学习工具箱<span>。</span></h1>
          <p>三个本地技能，一个刷题网站。按现在要做的事选工具。</p>
          <nav aria-label="工具箱目录"><a href="#compare">功能对比 ↓</a><a href="#review">复习怎么安排 ↓</a></nav>
        </div>
        <img src="{root}static/study.svg" width="360" height="148" alt="">
      </header>
      <section class="workbench" aria-label="工具使用指南">
        <nav class="tool-pick" aria-label="选择学习工具">
          <h2>我想做什么</h2>{''.join(nav)}
        </nav>
        <div class="practice">{''.join(panels)}</div>
      </section>
      <p class="tool-hint">复制提示词后，粘贴到已配置对应技能的 Codex 对话中。OfferForge 直接在浏览器中使用。</p>
      <section id="compare">
        <h2>功能对比</h2>
        <p>星数表示使用建议，三星为首选。点击工具名查看用法。</p>
        <table aria-label="四种工具的适用场景">
          <thead><tr><th scope="col">场景</th>{''.join(headers)}</tr></thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
      </section>
      <section id="review">
        <h2>复习怎么安排</h2>
        <p>用「请求超时后能否重试」练一次，先读懂，再讲清楚。</p>
        <ol>
          <li><a href="#skill-pair-programming">Pair Programming</a> 带你找出重试分支。先预测服务器写入成功、响应丢失时会发生什么。</li>
          <li><a href="#skill-knowledge-distill">knowledge-distill</a> 听你复述，把错误判断和一个反例补进已有的个人笔记。</li>
          <li><a href="#skill-offerforge">OfferForge</a> 练「什么是幂等」这类通用题。按卡片得分决定下次复习时间。</li>
          <li><a href="#skill-go-agent-recall">go-agent-recall</a> 追问「两个请求同时重试，哪一处能阻止重复写入」。回答后再对照源码。</li>
        </ol>
        <aside><strong>同一次回答只记一次</strong>
          <p>在我的本地配置里，knowledge-distill 和 go-agent-recall 共用 Obsidian 的复习记录。首次闭卷通过后，按时答对会在第 1、3、7 天复习，卡住则次日重练。OfferForge 单独排期，已经在里面刷的通用题，无需再到个人笔记里安排一次。</p>
        </aside>
      </section>
    </div>'''
