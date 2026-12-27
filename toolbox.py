"""Public examples for the study toolbox. Keep personal configuration out of the build."""
from html import escape

GITHUB = "https://github.com/xiaoxiaoniu1/"

# Key, project, public link, published note stem, question, reading, recap, interview.
PROJECTS = [
    ("modelscope", "ModelScope 5.1", GITHUB + "modelscope51-personal-agent",
     "01-ModelScope-5.1-个人智能体评测基准", "为什么用户等了五秒才看到首字？",
     "从一条聊天请求出发，带我对照 Python 的 ChatResponseRecord.ttft_ms 和 Go 的 UsageRecord.TTFTMs。先让我找出两个计时起点，再看依赖等待、排队和推理各占哪一段。",
     "我来画从提问到首字的时间线。请对照同一条回放的四个时间戳，检查我有没有重复计算等待时间，留下一个能验证瓶颈的对照实验。",
     "围绕首字延迟问我一道排障题。我答完后，改变并发槽数，追问哪些等待可能变短，以及用什么数据证明。"),
    ("opsguard", "OpsGuard-Agent", GITHUB + "opsguard-agent",
     "02-执行底座讲解与验证", "告警指向的服务一定是根因吗？",
     "从一条服务超时告警开始，沿着 OpenRCA 数据适配、证据提取、根因排序找到独立核验的位置。每到一步，先让我预测输入输出。",
     "我来解释一次根因排序。帮我把观察到的证据、模型的判断、程序实际验证的结果分开，标出还缺哪条反证。",
     "给我一条上游服务超时、下游也出现慢查询的告警。等我列出排查顺序，再追问下游恢复后如何重新排序。"),
    ("wsdm", "WSDM 2027", "",
     "02-WSDM-2027-Agentic-Search赛事与实验", "改了检索策略，为什么动作没变？",
     "从一条失败轨迹出发，带我检查查询、候选结果、状态更新和最终动作。先让我指出新旧策略第一次出现差异的位置。",
     "我来讲一组检索策略对照。请核对样本、模型和步数预算是否一致，分别记录召回变化、动作变化与最终得分。",
     "给我一道多步检索题。第一轮召回变好但总分持平，等我提出假设，再追问如何做单变量验证。"),
    ("pulsefeed", "PulseFeed", GITHUB + "PulseFeed",
     "92-热点点赞折叠与Outbox批量确认投递", "一条通知重投两次，用户会收到几条？",
     "带我追一条点赞通知，从事务写入 Outbox 到 RabbitMQ 确认和消费。遇到可能重复投递的位置先停下来，让我判断后果。",
     "我来画通知的完整时序。请用代码核对数据库提交、消息确认、消费去重的顺序，补一个宕机窗口和验证办法。",
     "假设通知已送达，但消费者在确认前退出。让我解释重投路径和幂等键，再追问并发消费者会怎样。"),
    ("omnidesk", "OmniDesk", GITHUB + "OmniDesk",
     "56-客服工单系统从零读懂：发票工单与Bug工单完整教程", "工单请求超时，还能直接重试吗？",
     "从客服创建工单开始，沿 Python 工具调用和 Go 网关追到数据库。让我先找出操作标识如何传递，再核对超时后的处理。",
     "我来复述一次跨服务超时。请区分请求未到达、已经写入但响应丢失两种情况，检查我的幂等方案能覆盖哪一种。",
     "同一笔工单超时后被重试。先问我怎样查证首次写入，再追问并发重试和不同请求复用同一标识的风险。"),
    ("cs336", "CS336", "https://cs336.stanford.edu/",
     "10-00-CS336课程总目录与知识依赖地图", "注意力层里的张量形状怎样变化？",
     "对照讲义，用一个短序列带我推导注意力计算的输入输出形状。先问我尝试过什么，只给概念提示。遵守课程约定，不给作业解法、代码或伪代码，不操作作业仓库。",
     "我来口述注意力的张量形状与因果遮罩。只核对概念和维度，指出我最容易混淆的一点，不给作业实现。",
     "先问我注意力的计算量如何随序列长度变化。我答完再追问训练和逐词生成的区别。只考原理。"),
]

# Category, invocation, task, example, usage note.
SKILLS = [
    ("常用", "$pair-programming", "结对读代码",
     "用导师模式带我读 PulseFeed 的第一条发帖请求。我先猜下一个函数，你再指出一处可以验证猜想的代码。只读，一次走一步。",
     "在项目目录中使用。持续会话依赖 ruflo，缺少时可去掉技能名，直接在对话里使用导师模式。"),
    ("常用", "$knowledge-distill", "整理个人笔记",
     "我刚学了 KV Cache。先让我合上材料复述，再找一条反例检查理解。核对讲义后，只补充已有的同主题笔记。",
     "需要本地 Obsidian 笔记权限。只想检查理解时，加上“仅预览，不写入”。"),
    ("常用", "$go-agent-recall", "闭卷复习与追问",
     "只复习今天到期的题，一次问一道，等我回答后再展示参考资料和纠错。没有到期题就停，不出新题。",
     "到期复习使用本地个人知识库配置，公开版需另行适配。只想练口述时，注明“只练习，不记录成绩”。"),
    ("课程", "$bilibili-render-pdf", "整理 B 站分集",
     "请把〈BV 号和分集〉中关于工具调用的一段整理成 Markdown 讲义，保留关键时间点、示例和自测题。只做这一集。",
     "把占位文字换成视频链接和分集，注明想要 Markdown、PDF 或两者。"),
    ("课程", "$youtube-render-pdf", "跟着原课读项目",
     "请对照〈YouTube 链接〉和已有的 Murmur 讲义，从发帖请求解释 Go 接口的调用顺序。输出一份带时间点的 Markdown 补充说明。",
     "附上原课链接和要核对的讲义。长视频可以指定起止时间。"),
    ("论文", "$scholar-search-skills", "找相关论文",
     "找三篇评测 Agent 长期记忆的原始论文。按记忆跨度、任务设置和是否公开数据对比，各给一个原文链接。",
     "先限定问题与筛选条件，适合确定精读清单。"),
    ("论文", "$paper-reader", "精读一篇论文",
     "精读附件中的论文。先讲它解决的问题，再带我看主结果图里的横纵轴、对照组和误差条，最后让我复述局限。",
     "附上论文原文或链接，指出想读懂的图表。"),
    ("论文", "$deep-research", "比较多篇研究",
     "比较长上下文和混合检索在技术问答中的评测证据。对齐语料、上下文预算和指标，列出无法直接比较的结果及原始出处。",
     "给出要做的决策和证据范围，适合在方案选择前使用。"),
    ("论文", "$pdf", "查原文图表",
     "请看所附 PDF 的主结果表和附录，核对样本数、指标单位和置信区间，逐项标出页码。",
     "提供 PDF 及要核实的数字，图表以原页为准。"),
    ("论文", "$paper-to-blog", "把论文讲成一篇文章",
     "把附件论文写成一篇中文精读草稿。从一个失败案例讲到实验设计，解释两张核心图，在结尾写出证据边界。只在本地预览。",
     "给出读者背景和原文。发布前另行检查图片、授权与个人信息。"),
    ("项目", "$mew-spec", "设计对照实验",
     "为首字延迟做一次单变量实验设计。列出基线、唯一改动、观测指标和停止条件，先交方案，暂不运行。",
     "适合实验开始前明确目标与验收标准。"),
    ("项目", "$orchestration", "分工核对证据",
     "安排两位助手只读检查同一批检索样本，一位核对评测代码，一位核对运行记录，最后合并冲突清单。",
     "需要可用的 Orca 环境。提前说明每个助手的范围和权限。"),
    ("项目", "/agy-codex", "协作拆解实验",
     "把一次检索消融实验拆成我负责的预测、Codex 可协助的核验和验收清单。先给分工，等我确认。",
     "在已配置工作流的 Antigravity 中使用此斜杠命令。"),
    ("求职", "$resume-builder", "写中文项目经历",
     "按附件的 Go 岗位要求，从我确认过的项目复盘中写两条中文简历要点，保留指标分母，标出需要补证据的部分。",
     "准备岗位描述和实际贡献。区分已有功能、个人实现和实测改进。"),
    ("求职", "$english-resume-builder", "写英文项目经历",
     "按附件岗位要求写两条英文项目经历。用具体动词交代职责与结果，只保留我能用代码和日志证明的数字。",
     "附上目标职位与项目事实，核对每个术语和数字。"),
    ("写作", "$academic-paper", "撰写论文段落",
     "根据附件实验表起草结果段。分别写主结果和消融结果，保留单位、样本数与不确定性，缺失信息标为待补。",
     "先提供可靠数据和目标章节。"),
    ("写作", "$academic-paper-reviewer", "模拟同行评审",
     "以审稿人视角检查这份实验稿，按影响程度列出三个问题，为每个问题指出原文位置和可行的补充分析。",
     "适合初稿完成后检查证据与主张是否匹配。"),
    ("写作", "$academic-pipeline", "规划研究步骤",
     "为一项记忆检索实验梳理从研究问题、数据质控到论文初稿的步骤。逐步标出输入、验收条件和不能越过的证据边界。",
     "先确定研究阶段和手头材料，按需要执行其中一段。"),
    ("写作", "$anti-defensive-writing", "精简论证",
     "检查附件讨论段中重复的限定和辩解。保留必要的不确定性与适用范围，给出逐句修改理由。",
     "适合润色已有段落，改后再核对论断强度。"),
    ("写作", "$ppt-workflow", "做组会汇报",
     "把所附实验结果规划成五页组会汇报。每页写一句核心结论、对应图表和讲解要点，先给大纲。",
     "指定听众、时长和可用素材。"),
    ("写作", "$paper2poster", "规划论文海报",
     "根据所附论文规划一张竖版会议海报。让研究问题、方法图和核心结果依次可读，标出原图来源。",
     "附上论文和会议规定的版面尺寸。"),
]

STEPS = [
    ("读代码", "pair-programming", "先预测下一步，再对照源码。缺少 ruflo 时可删掉技能名，直接用导师模式。"),
    ("做复盘", "knowledge-distill", "检查预览后，想保存就说「把这次复述补到原笔记，按实际表现安排复习」。"),
    ("练面试", "go-agent-recall", "示例只练口述。需要记分时，把最后一句换成「记录本次回答并安排复习」。"),
]
ICONS = [
    "M3 4h18v13H3zM8 21h8m-4-4v4M6 11h2l2-4 4 7 2-4h2",
    "M12 2l9 4v6c0 5-5 8-9 10-4-2-9-5-9-10V6zM8 12l3 3 5-6",
    "M16 16l5 5M18 10.5A7.5 7.5 0 1 1 3 10.5a7.5 7.5 0 1 1 15 0ZM8 10h5m-5 3h3",
    "M3 6l9-4 9 4-9 4zM3 11l9 4 9-4M3 16l9 5 9-5",
    "M3 14V11a9 9 0 0 1 18 0v5a4 4 0 0 1-4 4h-4M3 11h4v6H3zM17 11h4v6h-4z",
    "M3 4q4-2 9 1 5-3 9-1v15q-4-2-9 1-5-3-9-1zM12 5v15",
]


def icon(path):
    return (f'<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="{path}"/></svg>')


def prompt_box(text):
    copy = icon("M9 9h12v12H9zM5 15H3V3h12v2")
    return f'''<div class="sample"><p>{escape(text)}</p>
        <button type="button" data-copy>{copy}<span aria-live="polite">复制提示词</span></button></div>'''


def search_entries(root):
    yield dict(id="skills", title="学习工具箱", category="工具箱", section="项目与复习",
               url=f"{root}skills/", text="OfferForge 八股 面经 学习项目 GitHub 提示词 " +
               " ".join(p[1] for p in PROJECTS), summary="选项目，复制读代码、做复盘或模拟面试的提示词。")
    for group, command, label, example, tip in SKILLS:
        yield dict(id=command[1:], title=f"{label} · {command}", section=group, category="工具箱",
                   url=f"{root}skills/#skill-{command[1:]}", text=example, summary=tip)


def render(root, vault):
    buttons, panels, rows = [], [], []
    for i, (slug, name, url, stem, question, read, recap, interview) in enumerate(PROJECTS):
        buttons.append(f'''<button type="button" data-project="{slug}" aria-pressed="{str(not i).lower()}">
          {icon(ICONS[i])}{name}<span aria-hidden="true">›</span></button>''')
        note = vault.resolve_note(stem)
        fallback = "courses/" if slug == "cs336" else "projects/"
        note_url = root + (note.url_rel if note else fallback)
        source = "课程官网" if slug == "cs336" else "GitHub"
        link = f'<a href="{url}" target="_blank" rel="noopener">{source} ↗</a>' if url else ""
        kind = "原理" if slug == "cs336" else "项目"
        prompts = [
            f"$pair-programming 用对话导师模式陪我学 {name}。{read} 一次只问一步，不替我改代码。",
            f"$knowledge-distill 帮我复盘 {name}。{recap} 先听我讲，再核对材料。只预览对原笔记的补充。",
            f"$go-agent-recall 模拟 {name} {kind}面试。{interview} 一次一题，先不给答案。只练习，不记成绩。",
        ]
        boxes = []
        for j, text in enumerate(prompts):
            _, name_id, hint = STEPS[j]
            boxes.append(f'''<div data-example="{j}" {'hidden' if j else ''}>
              {prompt_box(text)}
              <p class="step-note">{hint} <a href="#skill-{name_id}">用法 ↓</a></p></div>''')
        panels.append(f'''<article data-panel="{slug}" {'hidden' if i else ''}>
          <div class="project-line"><b>{name}</b><a href="{note_url}">学习笔记 →</a>{link}</div>
          <h2>{question}</h2>{''.join(boxes)}</article>''')

    filters = []
    for group in dict.fromkeys(["全部"] + [s[0] for s in SKILLS]):
        filters.append(f'<button type="button" data-filter="{group}" aria-pressed="{str(group == "全部").lower()}">{group}</button>')
    for group, command, label, example, tip in SKILLS:
        client = "Antigravity" if command.startswith("/") else "Codex"
        rows.append(f'''<details id="skill-{command[1:]}" data-group="{group}">
          <summary><small>{group}</small><strong>{label}</strong><code>{command}</code>
          {icon('m6 9 6 6 6-6')}</summary>
          <div class="guide"><p><b>{client}</b> · {tip}</p>{prompt_box(command + " " + example)}</div>
        </details>''')
    steps = "".join(f'<button type="button" data-step="{j}" aria-pressed="{str(not j).lower()}"><span>0{j+1}</span>{step}</button>'
                    for j, (step, _, _) in enumerate(STEPS))
    return f'''
    <div class="toolbox">
      <header class="tool-intro">
        <div>
          <h1>学习工具箱<span>。</span></h1>
          <p>选一个项目和学习步骤，复制提示词到 Codex。</p>
          <nav aria-label="工具箱目录"><a href="#catalog">技能速查 ↓</a><a href="#review">八股与复习 ↓</a></nav>
        </div>
        <img src="{root}static/study.svg" width="360" height="148" alt="">
      </header>
      <section class="workbench" aria-label="项目练习">
        <div class="project-pick" role="group" aria-label="选择项目">
          <h2>项目与课程</h2>{''.join(buttons)}
        </div>
        <div class="practice">
          <div class="step-pick" role="group" aria-label="学习步骤">{steps}</div>
          <div aria-live="polite">{''.join(panels)}</div>
        </div>
      </section>
      <p class="tool-hint">在相应的项目目录里打开对话。使用前确认已安装对应技能。网页只复制文字，不会执行命令或改动笔记。</p>
      <section id="catalog" aria-labelledby="catalog-title">
        <div class="catalog-head">
          <h2 id="catalog-title">技能速查 <small id="result-count" aria-live="polite">{len(rows)}</small></h2>
          <label>{icon(ICONS[2])}<input type="search" id="skill-search" placeholder="搜技能名或用途" aria-label="搜索技能" autocomplete="off"></label>
        </div>
        <div class="filters" role="group" aria-label="按用途筛选">{''.join(filters)}</div>
        <div class="skill-rows">{''.join(rows)}</div>
        <p id="no-skills" hidden>没有匹配的技能。<button type="button">清空筛选</button></p>
      </section>
      <section id="review" aria-labelledby="review-title">
        <h2 id="review-title">八股与复习</h2>
        <p>通用题用卡片反复练，自己的项目取舍用口述验证。同一道题只在一处安排复习。</p>
        <div class="review-grid">
          <div><h3>刷通用题</h3>
            <p>打开 OfferForge 先试一张卡，遮住答案口述，再逐项核对得分点。保存进度需另配题库。</p>
            <a href="https://offerlib.pages.dev/">打开 OfferForge ↗</a><a href="https://github.com/zaughterCoding/OfferForge">使用说明 ↗</a></div>
          <div><h3>练项目追问</h3>
            <p>用 go-agent-recall 追问一次失败案例。个人笔记排期依赖本机配置，与 OfferForge 分开记录。</p>
            <a href="#skill-go-agent-recall">查看用法 ↑</a><a href="{GITHUB}go-agent-recall">技能仓库 ↗</a></div>
          <div><h3>找新的面试题</h3>
            <p>从公开面经挑一题，把场景换成熟悉的项目。先独立作答，再查 Go 文档或源码。</p>
            <a href="https://github.com/limouren2000/agent-interview">Agent 面经 ↗</a><a href="https://github.com/Weikezi-AI/GoGuide">GoGuide ↗</a></div>
        </div>
        <p class="tool-more">更多入口
          <a href="https://goclub.space/docs/blog/go-backend-roadmap/">GoClub 视频路线 ↗</a>
          <a href="{root}algorithms/">算法题解 →</a>
          <a href="{root}courses/">课程笔记 →</a>
          <a href="{GITHUB}xiaoli2002/tree/main/skills/paper-to-blog">paper-to-blog ↗</a>
        </p>
      </section>
    </div>'''
