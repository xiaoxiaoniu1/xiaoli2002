
> **Harness 层**：MCP Tools — 连接服务、发现工具，并把它们加入 Agent 的工具循环。

# 问题

前面的基础工具都直接写在 `code.py` 里。接入文档系统和部署平台时，我们还可以继续手写 `search_docs`、`deploy_status` 和 `trigger_deploy`，但每增加一个服务，都要重新维护工具定义、参数格式和调用代码。

MCP 把这部分拆成两个角色：server 提供工具列表和调用入口，Harness 负责连接、命名、权限检查，并把发现的工具交给模型。

![MCP Architecture|589](https://github.com/shareAI-lab/learn-claude-code/raw/main/s14_mcp_plugin/images/mcp-architecture.svg)

# MCP 的基本原理

这一节的核心目标是：**让 Agent 不再局限于 Harness 中提前写好的工具，而是可以通过统一协议发现并调用外部工具。**

首先要注意，你上传的这份代码并没有真正建立 MCP 通信连接，而是在 Python 程序内部模拟 MCP 的工具发现和调用机制。这是一份用于理解架构的教学代码。

## 1.为什么需要MCP？

在前面学习的 Agent 架构中，我们的工具都是直接定义在 Python 程序中的。

例如：

```python
BASE_HANDLERS = {
    "bash": run_bash,
    "read_file": run_read,
    "write_file": run_write,
    "edit_file": run_edit,
    "glob": run_glob,
}
```

如果现在想让 Agent 支持 GitHub、数据库、浏览器、Google Drive 等工具，按照之前的设计，就需要在 Harness 中分别编写对应的工具函数。

![589](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20240%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%228%22%20y%3D%2212%22%20width%3D%22102%22%20height%3D%2240%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%2236%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EClaude%20Code%3C%2Ftext%3E%3Crect%20x%3D%22119%22%20y%3D%2212%22%20width%3D%22102%22%20height%3D%2240%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2236%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3ECodex%3C%2Ftext%3E%3Crect%20x%3D%22230%22%20y%3D%2212%22%20width%3D%22102%22%20height%3D%2240%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22281%22%20y%3D%2236%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E5%85%B6%E4%BB%96%20Agent%3C%2Ftext%3E%3Cpath%20d%3D%22M%2059%2053%20L%2059%20183%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.3%22%20opacity%3D%22.85%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M%2059%2053%20L%20170%20183%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.3%22%20opacity%3D%22.85%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M%2059%2053%20L%20281%20183%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.3%22%20opacity%3D%22.85%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M%20170%2053%20L%2059%20183%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.3%22%20opacity%3D%22.85%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M%20170%2053%20L%20170%20183%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.3%22%20opacity%3D%22.85%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M%20170%2053%20L%20281%20183%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.3%22%20opacity%3D%22.85%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M%20281%2053%20L%2059%20183%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.3%22%20opacity%3D%22.85%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M%20281%2053%20L%20170%20183%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.3%22%20opacity%3D%22.85%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M%20281%2053%20L%20281%20183%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.3%22%20opacity%3D%22.85%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%22108%22%20y%3D%22102%22%20width%3D%22124%22%20height%3D%2229%22%20rx%3D%224%22%20fill%3D%22%23b7791f%22%20fill-opacity%3D%22.95%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22120%22%20font-size%3D%2212%22%20fill%3D%22%23ffffff%22%20text-anchor%3D%22middle%22%3E%E5%88%86%E5%88%AB%E5%BC%80%E5%8F%91%E9%80%82%E9%85%8D%E4%BB%A3%E7%A0%81%3C%2Ftext%3E%3Crect%20x%3D%228%22%20y%3D%22184%22%20width%3D%22102%22%20height%3D%2240%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%22208%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EGitHub%3C%2Ftext%3E%3Crect%20x%3D%22119%22%20y%3D%22184%22%20width%3D%22102%22%20height%3D%2240%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22208%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E6%95%B0%E6%8D%AE%E5%BA%93%3C%2Ftext%3E%3Crect%20x%3D%22230%22%20y%3D%22184%22%20width%3D%22102%22%20height%3D%2240%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22281%22%20y%3D%22208%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E6%B5%8F%E8%A7%88%E5%99%A8%3C%2Ftext%3E%3C%2Fsvg%3E)

![589](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20228%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%228%22%20y%3D%2210%22%20width%3D%22102%22%20height%3D%2240%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%2234%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EClaude%20Code%3C%2Ftext%3E%3Cpath%20d%3D%22M%2059%2050%20V%2091%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%22119%22%20y%3D%2210%22%20width%3D%22102%22%20height%3D%2240%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2234%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3ECodex%3C%2Ftext%3E%3Cpath%20d%3D%22M%20170%2050%20V%2091%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%22230%22%20y%3D%2210%22%20width%3D%22102%22%20height%3D%2240%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22281%22%20y%3D%2234%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E5%85%B6%E4%BB%96%20Agent%3C%2Ftext%3E%3Cpath%20d%3D%22M%20281%2050%20V%2091%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%228%22%20y%3D%2291%22%20width%3D%22324%22%20height%3D%2244%22%20rx%3D%226%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22110%22%20font-size%3D%2214%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3EMCP%20%E7%BB%9F%E4%B8%80%E9%80%9A%E4%BF%A1%E5%8D%8F%E8%AE%AE%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22125%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E7%BB%9F%E4%B8%80%E5%8F%91%E7%8E%B0%E3%80%81%E8%B0%83%E7%94%A8%E3%80%81%E8%BF%94%E5%9B%9E%E7%BB%93%E6%9E%9C%3C%2Ftext%3E%3Cpath%20d%3D%22M%2059%20135%20V%20175%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%228%22%20y%3D%22175%22%20width%3D%22102%22%20height%3D%2240%22%20rx%3D%226%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%2259%22%20y%3D%22199%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EGitHub%20Server%3C%2Ftext%3E%3Cpath%20d%3D%22M%20170%20135%20V%20175%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%22119%22%20y%3D%22175%22%20width%3D%22102%22%20height%3D%2240%22%20rx%3D%226%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22199%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E6%95%B0%E6%8D%AE%E5%BA%93%20Server%3C%2Ftext%3E%3Cpath%20d%3D%22M%20281%20135%20V%20175%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%22230%22%20y%3D%22175%22%20width%3D%22102%22%20height%3D%2240%22%20rx%3D%226%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%22281%22%20y%3D%22199%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E6%B5%8F%E8%A7%88%E5%99%A8%20Server%3C%2Ftext%3E%3C%2Fsvg%3E)

MCP（Model Context Protocol，模型上下文协议）类似于 USB 接口标准。

只要 Agent 和外部服务都遵循这一标准，就可以通过通用的 MCP 客户端进行交互，而不必针对每一个服务重新编写工具调用逻辑。

**MCP 本身不是工具，而是让 Agent 接入外部工具和上下文的标准协议。**

## 2.MCP的三个核心角色

MCP 采用 Host–Client–Server 架构。

![589](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20315%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%229%22%20y%3D%229%22%20width%3D%22322%22%20height%3D%22186%22%20rx%3D%229%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.05%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2230%22%20font-size%3D%2213%22%20font-weight%3D%22bold%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EMCP%20Host%EF%BC%88Agent%20%E5%BA%94%E7%94%A8%EF%BC%89%3C%2Ftext%3E%3Crect%20x%3D%2296%22%20y%3D%2243%22%20width%3D%22148%22%20height%3D%2234%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.14%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2264%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3ELLM%3C%2Ftext%3E%3Cpath%20d%3D%22M166%2077%20V94%20M174%2094%20V77%22%20stroke%3D%22currentColor%22%20stroke-opacity%3D%22.6%22%2F%3E%3Crect%20x%3D%2248%22%20y%3D%2294%22%20width%3D%22244%22%20height%3D%2236%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.14%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22116%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EAgent%20Loop%20%2F%20Harness%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20130%20L65%20153%22%20stroke%3D%22%2364748b%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%2220%22%20y%3D%22153%22%20width%3D%2290%22%20height%3D%2229%22%20rx%3D%225%22%20fill%3D%22%232563eb%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%232563eb%22%2F%3E%3Ctext%20x%3D%2265%22%20y%3D%22171%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EMCP%20Client%3C%2Ftext%3E%3Cpath%20d%3D%22M62%20182%20V258%20M68%20258%20V182%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.4%22%2F%3E%3Cpath%20d%3D%22M58%20251%20L62%20258%20L66%20251%20M64%20189%20L68%20182%20L72%20189%22%20fill%3D%22none%22%20stroke%3D%22%2316a34a%22%2F%3E%3Cpath%20d%3D%22M170%20130%20L170%20153%22%20stroke%3D%22%2364748b%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%22125%22%20y%3D%22153%22%20width%3D%2290%22%20height%3D%2229%22%20rx%3D%225%22%20fill%3D%22%232563eb%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%232563eb%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22171%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EMCP%20Client%3C%2Ftext%3E%3Cpath%20d%3D%22M167%20182%20V258%20M173%20258%20V182%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.4%22%2F%3E%3Cpath%20d%3D%22M163%20251%20L167%20258%20L171%20251%20M169%20189%20L173%20182%20L177%20189%22%20fill%3D%22none%22%20stroke%3D%22%2316a34a%22%2F%3E%3Cpath%20d%3D%22M170%20130%20L275%20153%22%20stroke%3D%22%2364748b%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%22230%22%20y%3D%22153%22%20width%3D%2290%22%20height%3D%2229%22%20rx%3D%225%22%20fill%3D%22%232563eb%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%232563eb%22%2F%3E%3Ctext%20x%3D%22275%22%20y%3D%22171%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EMCP%20Client%3C%2Ftext%3E%3Cpath%20d%3D%22M272%20182%20V258%20M278%20258%20V182%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.4%22%2F%3E%3Cpath%20d%3D%22M268%20251%20L272%20258%20L276%20251%20M274%20189%20L278%20182%20L282%20189%22%20fill%3D%22none%22%20stroke%3D%22%2316a34a%22%2F%3E%3Crect%20x%3D%22138%22%20y%3D%22211%22%20width%3D%2264%22%20height%3D%2222%22%20rx%3D%224%22%20fill%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22226%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22white%22%3EMCP%20%E5%8D%8F%E8%AE%AE%3C%2Ftext%3E%3Crect%20x%3D%2218%22%20y%3D%22258%22%20width%3D%2294%22%20height%3D%2245%22%20rx%3D%225%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%2265%22%20y%3D%22276%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EGitHub%3C%2Ftext%3E%3Ctext%20x%3D%2265%22%20y%3D%22291%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EMCP%20Server%3C%2Ftext%3E%3Crect%20x%3D%22123%22%20y%3D%22258%22%20width%3D%2294%22%20height%3D%2245%22%20rx%3D%225%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22276%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EDatabase%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22291%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EMCP%20Server%3C%2Ftext%3E%3Crect%20x%3D%22228%22%20y%3D%22258%22%20width%3D%2294%22%20height%3D%2245%22%20rx%3D%225%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%22275%22%20y%3D%22276%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EBrowser%3C%2Ftext%3E%3Ctext%20x%3D%22275%22%20y%3D%22291%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EMCP%20Server%3C%2Ftext%3E%3C%2Fsvg%3E)

|组件|作用|对应实例|
|---|---|---|
|MCP Host|管理模型、工具、权限和连接|Claude Code、Codex、自建 Agent|
|MCP Client|负责与 MCP Server 通信|Harness 中的 MCP 客户端模块|
|MCP Server|提供具体的外部能力|GitHub MCP Server、数据库 MCP Server|
|LLM|判断何时使用什么工具|Claude、GPT 等模型|

通常，一个 Host 可以管理多个 MCP Client，每个 Client 对接相应的 Server。

这里尤其需要理解：**LLM 不直接与 MCP Server 通信，真正执行通信的是 Harness 中的 MCP Client。**

## 3.MCP Server可以提供什么

MCP 不仅仅是用来提供工具的，它有三类核心服务端能力。

|能力|含义|例子|
|---|---|---|
|Tools|可调用的函数|查询数据库、创建 GitHub Issue|
|Resources|可读取的上下文资源|文件内容、数据库结构|
|Prompts|可复用的提示词模板|代码审查模板|
通常 Tools 由模型选择调用，Resources 由应用管理，Prompts 由用户选择使用

你目前的 s14 代码只实现了 **Tools** 这一部分，并没有涉及 Resources 和 Prompts。

## 4.MCP是如何通信的

MCP 使用 JSON-RPC 2.0 进行消息交互。你可以暂时把它理解为：两个程序通过具有统一格式的 JSON 消息进行沟通。

常见的通信方式有：

|通信方式|原理|使用场景|
|---|---|---|
|stdio|通过子进程的标准输入和输出传递消息|本地 MCP Server|
|Streamable HTTP|通过 HTTP 请求传递消息|本地或远程 MCP Server|
|HTTP + SSE|较早的 HTTP 通信方式|兼容旧服务器|
以 stdio 为例，你之前学习过 Python 进程，可以把它理解为同时存在两个程序：

![[Pasted image 20261209210532.png]]

因此，即使你只在终端中启动了一个 Agent 程序，它也可以在内部启动其他 MCP Server 进程，不需要你手动打开多个终端。

## 5.一次完整的MCP调用过程

假设用户要求：

> 帮我查询一下 Python 的官方文档。

整个过程可以分为五个步骤。

![[Pasted image 20261209210635.png|700]]

**① 初始化连接**

Client 和 Server 建立连接，协商协议版本和双方支持的能力。

**② 发现工具（tools/list）**

Client 向 Server 询问：你有什么工具？

发送的消息类似于：

```JSON
{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/list"
}
```

Server 返回类似这样的工具定义（这里只展示 `result` 的内容）：

```JSON
{
    "tools": [
        {
            "name": "search",
            "description": "Search documentation",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        }
    ]
}
```

这个工具定义与之前你学习的 Function Calling 中的工具定义非常相似。

**③ 将工具定义提供给 LLM**

Harness 将 MCP 工具定义转换成模型 API 所需要的格式，再发送给模型。

此时模型才知道自己可以使用 `search` 工具。

**④ 调用工具（tools/call）**

当模型决定调用 `search` 时，Harness 中的 MCP Client 向 Server 发送：

```JSON
{
    "jsonrpc": "2.0",
    "id": 2,
    "method": "tools/call",
    "params": {
        "name": "search",
        "arguments": {
            "query": "Python"
        }
    }
}
```

Server 执行对应的函数，再返回执行结果。

**⑤ 将工具结果返回给模型**

Harness 把结果作为 `tool_result` 加入 `messages`，继续执行 Agent Loop，最终由 LLM 生成回答。

所以，MCP 并没有改变原来的 Agent Loop 原理，只是增加了一种获取和执行工具的方式。

# 如何实际使用 MCP

为了让你理解真正的 MCP，我先给出一个最简单的 Python 示例。这里采用官方 Python SDK v2 的接口，需要 Python 3.11 或以上版本。

## 1.创建 MCP server

安装 SDK：

```python
pip install "mcp>=2,<3"
```

创建 `server.py`：

```python
from mcp.server import MCPServer

mcp = MCPServer("calculator")


@mcp.tool()
def multiply(a: int, b: int) -> int:
    """Calculate the product of two numbers."""
    return a * b


if __name__ == "__main__":
    mcp.run()
```

这里的 `@mcp.tool()` 是 Python 装饰器，作用是将 `multiply` 注册为 MCP 工具。

SDK 会根据函数名、类型注解和文档字符串自动生成工具定义，并处理底层的 MCP 通信。

## 2.创建 MCP client

创建 `client.py`：

```python
import asyncio
import sys
from mcp import Client, StdioServerParameters

server = StdioServerParameters(
    command=sys.executable,
    args=["server.py"]
)


async def main():
    async with Client(server) as client:

        # 发现工具
        tools = await client.list_tools()
        print(tools)

        # 调用工具
        result = await client.call_tool(
            "multiply",
            {"a": 3, "b": 5}
        )

        print(result.content)


asyncio.run(main())
```

在两个文件所在的目录执行：

```Bash
python client.py
```

预期工具返回的计算结果为 `15`。

这里的 `async` 和 `await` 暂时可以理解为等待异步通信完成的语法。Client 会自动启动 Server 子进程、建立连接、发送请求并接收结果。

这个示例没有使用 LLM，也不需要模型的 API Key。MCP 通信本身是独立于模型的。

以上示例依据官方 SDK 文档编写，未在当前环境中实际安装运行

## 3.MCP和 Function Calling 的区别

这是理解整个 s14 最重要的地方之一。

![700](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20272%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%2265%22%20y%3D%228%22%20width%3D%22210%22%20height%3D%2242%22%20rx%3D%226%22%20stroke%3D%22%2364748b%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2226%22%20font-size%3D%2213%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3ELLM%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%2241%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3E%E5%86%B3%E5%AE%9A%E4%BD%BF%E7%94%A8%E4%BB%80%E4%B9%88%E5%B7%A5%E5%85%B7%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2050%20V100%20M165%2094%20L170%20100%20L175%2094%22%20stroke%3D%22%232563eb%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22182%22%20y%3D%2270%22%20font-size%3D%2212%22%20fill%3D%22%232563eb%22%20font-weight%3D%22bold%22%3EFunction%20Calling%3C%2Ftext%3E%3Ctext%20x%3D%22182%22%20y%3D%2285%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E5%B7%A5%E5%85%B7%E5%90%8D%20%2B%20%E5%8F%82%E6%95%B0%3C%2Ftext%3E%3Crect%20x%3D%2265%22%20y%3D%22101%22%20width%3D%22210%22%20height%3D%2243%22%20rx%3D%226%22%20stroke%3D%22%2364748b%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22119%22%20font-size%3D%2213%22%20font-weight%3D%22bold%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EHarness%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22133%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E8%B4%9F%E8%B4%A3%E6%89%A7%E8%A1%8C%E5%B7%A5%E5%85%B7%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20144%20V162%20H70%20V214%20M65%20208%20L70%20214%20L75%20208%22%20stroke%3D%22%2364748b%22%20stroke-width%3D%221.4%22%20fill%3D%22none%22%2F%3E%3Cpath%20d%3D%22M170%20162%20H270%20V214%20M265%20208%20L270%20214%20L275%20208%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.4%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%2277%22%20y%3D%22183%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E7%9B%B4%E6%8E%A5%E8%B0%83%E7%94%A8%3C%2Ftext%3E%3Ctext%20x%3D%22206%22%20y%3D%22183%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22%2316a34a%22%3EMCP%3C%2Ftext%3E%3Ctext%20x%3D%22195%22%20y%3D%22198%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3Etools%2Fcall%3C%2Ftext%3E%3Crect%20x%3D%225%22%20y%3D%22215%22%20width%3D%22130%22%20height%3D%2246%22%20rx%3D%226%22%20stroke%3D%22%2364748b%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%2F%3E%3Ctext%20x%3D%2270%22%20y%3D%22234%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E5%86%85%E7%BD%AE%E5%B7%A5%E5%85%B7%3C%2Ftext%3E%3Ctext%20x%3D%2270%22%20y%3D%22249%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Ebash%20%2F%20read_file%3C%2Ftext%3E%3Crect%20x%3D%22205%22%20y%3D%22215%22%20width%3D%22130%22%20height%3D%2246%22%20rx%3D%226%22%20stroke%3D%22%2316a34a%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.1%22%2F%3E%3Ctext%20x%3D%22270%22%20y%3D%22234%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EMCP%20Server%3C%2Ftext%3E%3Ctext%20x%3D%22270%22%20y%3D%22249%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E6%89%A7%E8%A1%8C%E5%A4%96%E9%83%A8%E5%87%BD%E6%95%B0%3C%2Ftext%3E%3C%2Fsvg%3E)

| 对比项      | Function Calling | MCP                    |
| -------- | ---------------- | ---------------------- |
| 通信对象     | LLM 与 Harness    | MCP Client 与 Server    |
| 核心作用     | 让模型选择工具和参数       | 发现并调用外部工具              |
| 工具执行     | 由 Harness 调度     | 由 MCP Server 执行 MCP 工具 |
| 是否依赖 LLM | 是                | 否                      |
| 是否可以同时使用 | 可以               | 可以                     |
**Function Calling 解决的是模型如何表达调用工具的意图，MCP 解决的是 Agent 如何接入和调用外部工具。**

两者不是替代关系，而是互相配合的关系。

# s14源码详细解读

现在回到你的 learn-claude-code 代码。这一节新增的核心模块如下。

![[Pasted image 20261209211742.png|700]]

## 1.**MCPClient：模拟客户端**

首先定义了一个类：

```python
class MCPClient:

    def __init__(self, name: str):
        self.name = name
        self.tools: list[dict] = []
        self._handlers: dict[str, callable] = {}
```

这三个变量分别表示：

|变量|作用|
|---|---|
|`self.name`|服务器名称|
|`self.tools`|工具定义，供模型查看|
|`self._handlers`|工具对应的实际执行函数|

接下来是两个核心方法，我省略了其中的异常检查代码：

```python
def register(self, tool_defs, handlers):
    self.tools = list(tool_defs)
    self._handlers = dict(handlers)
```

`register()` 用于注册工具定义与工具函数。

```python
def call_tool(self, tool_name, args):
    handler = self._handlers.get(tool_name)
    return str(handler(**args))
```

`call_tool()` 根据工具名称找到对应的函数，并传入参数执行。

这里的 `**args` 是 Python 字典解包语法，例如：

```python
args = {"query": "Python"}

handler(**args)

# 等价于
handler(query="Python")
```

注意，这个 `MCPClient` 类同时承担了部分客户端和服务器的职责。真实 MCP Client 不需要直接保存服务器内部的执行函数。

## 2.**MOCK_SERVERS：模拟 MCP Server**

这份代码定义了两个模拟服务器：

![[Pasted image 20261209213049.png]]

以 `docs` 为例，简化后的代码如下：

```python
def _mock_server_docs():

    server = MCPClient("docs")

    server.register(
        tool_defs=[
            {
                "name": "search",
                "description": "Search the documentation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"}
                    },
                    "required": ["query"]
                }
            }
        ],
        handlers={
            "search": lambda query:
                f"[docs] Found 3 results for '{query}'"
        }
    )

    return server
```

这里的 `lambda` 是匿名函数，等价于：

```python
def search(query):
    return f"[docs] Found 3 results for '{query}'"
```

所以这个工具实际上没有搜索任何文档，只是返回一段固定格式的字符串。

最后，把两个服务器的创建函数放进字典：

```python
MOCK_SERVERS = {
    "docs": _mock_server_docs,
    "deploy": _mock_server_deploy,
}
```

## 3.connect_mcp()：连接服务器

程序启动时，并没有连接任何 MCP Server。

```python
mcp_clients = {}
```

同时，在原来的内置工具中增加了一个新工具：

```python
BUILTIN_TOOLS = [*BASE_TOOLS, CONNECT_TOOL]
```

这个 `CONNECT_TOOL` 就是 `connect_mcp`。

当 LLM 决定连接 `docs` 服务器时，会触发以下函数（简化版）：

```python
def connect_mcp(name: str):

    if name in mcp_clients:
        return "Already connected"

    factory = MOCK_SERVERS.get(name)

    server = factory()

    mcp_clients[name] = server
```

具体执行过程：

![[Pasted image 20261210085207.png]]

实际上，这里所谓的连接，就是创建一个 Python 对象并将其存入字典。

真实的 MCP 连接则需要建立通信通道、初始化并发现服务器的工具。

## **4. assemble_tool_pool()：动态构建工具池**

**这是整个 s14 最核心的函数。**

原来的 Agent 使用固定的工具列表，现在改成了动态工具列表。

```python
def assemble_tool_pool():

    tools = list(BUILTIN_TOOLS)
    handlers = dict(BUILTIN_HANDLERS)

    for server_name, server in mcp_clients.items():

        for tool_def in server.tools:

            raw_name = tool_def["name"]

            prefixed = f"mcp__{server_name}__{raw_name}"

            tools.append({
                "name": prefixed,
                "description": tool_def["description"],
                "input_schema": tool_def["inputSchema"],
            })

            handlers[prefixed] = make_mcp_handler(
                server, raw_name
            )

    return tools, handlers
```

以上省略了源码中的名称规范化、冲突检测、Schema 检查和权限设置。

这个函数主要做了三件事。

第一，将 MCP 工具与内置工具合并。

第二，给 MCP 工具添加命名空间，避免不同服务器的工具重名。

```
search
    ↓
mcp__docs__search

status
    ↓
mcp__deploy__status
```

第三，将 MCP 工具定义转换成 Anthropic API 可以接收的工具定义，例如把 `inputSchema` 转换为 `input_schema`。

## 5.**make_mcp_handler()：如何执行外部工具？**

源码中还有一个很短、但很重要的函数:

```python
def make_mcp_handler(client: MCPClient, tool: str):
    return lambda **kwargs: client.call_tool(tool, kwargs)
```

它使用了 Python 的闭包（Closure）。

如果你对闭包不熟悉，可以把它理解成下面这种写法：

```python
def make_mcp_handler(client, tool):

    def handler(**kwargs):
        return client.call_tool(tool, kwargs)

    return handler
```

它会生成一个已经绑定了指定服务器和工具名称的函数。

例如：

```python
handler = make_mcp_handler(docs_server, "search")

handler(query="Python")
```

最终就等价于：

```python
docs_server.call_tool(
    "search",
    {"query": "Python"}
)
```

这样设计之后，原本的 `execute_tool()` 就不需要区分内置工具和 MCP 工具了，两者都可以通过下面的方式执行：

```python
handler = handlers.get(block.name)
output = handler(**block.input)
```

这就是一种工具执行接口的统一。

## 6.**Hook：外部工具的权限管理**

这里复用了之前 s04 中学习的 Hook 机制。

```python
MCP_HOST_POLICY = {
    ("docs", "search"): "allow",
    ("docs", "get_version"): "allow",
    ("deploy", "status"): "allow",
    ("deploy", "trigger"): "confirm",
}
```

| 工具                 | 权限   |
| ------------------ | ---- |
| `docs.search`      | 直接执行 |
| `docs.get_version` | 直接执行 |
| `deploy.status`    | 直接执行 |
| `deploy.trigger`   | 用户确认 |
每次执行工具前，都会触发 `PreToolUse` Hook。

```python
if block.name.startswith("mcp__"):

    policy = mcp_tool_policies.get(
        block.name, "confirm"
    )

    if policy != "allow":
        if input("Allow? [y/N] ") not in {"y", "yes"}:
            return "Permission denied by user"
```

这样即使 LLM 决定执行部署操作，也必须先经过用户确认。

这里还有一个重要的安全设计：**工具的权限由 Host 决定，而不是由 MCP Server 自己决定。** Server 提供的 `readOnlyHint` 等注解不能直接作为授权依据。

## **7. Agent Loop 的改动**

原来的 Agent Loop 中，工具列表是固定的。

现在变成：

```python
def agent_loop(messages):

    while True:

        tools, handlers = assemble_tool_pool()

        response = client.messages.create(
            model=MODEL,
            system=assemble_system_prompt(),
            messages=messages,
            tools=tools,
            max_tokens=8000,
        )

        # 后续工具执行逻辑基本不变
```

最关键的就是这一行：

```python
tools, handlers = assemble_tool_pool()
```

它被放在了 `while True` 的内部，而不是外部。

这是因为每次循环后，Agent 可用的工具都可能发生变化。

这里还需要区分两个概念：

- 同一次用户对话中，可以存在多次 LLM 调用。连接 MCP 后，需要进入下一次 Agent Loop 迭代，模型才能获得新增的工具。
    
- 不同用户对话之间，只要 Python 程序没有退出，`mcp_clients` 这个全局字典就仍然存在，因此不需要每次对话都重新连接服务器。

学习这一节，最需要掌握三个概念：

- **工具发现（Discovery）**：Agent 可以获取外部服务器提供的工具。
- **动态注册（Registration）**：将外部工具加入模型的可用工具列表。
- **统一调度（Dispatch）**：使用同一个工具执行接口调用内置工具和外部工具。

# MCP 2.0

首先明确一下版本和背景：

- MCP 最初由 Anthropic 于 2024 年 11 月推出，是一个开放协议，而不是 Claude Code 独有的协议。
- 2026 年 7 月 28 日，MCP 发布了自诞生以来规模最大的一次协议架构更新。
- 严格来说，新协议的正式版本号是 `2026-07-28`，而 Python SDK 同期升级到了 `v2.0.0`。截至 2026 年 12 月 9 日，官方当前正式协议仍然是这个版本。

下面将旧版 MCP（`2025-11-25`）和新版 MCP（`2026-07-28`）进行对比。

这次更新最核心的变化是：

**从有状态的双向通信协议（Stateful），转变为无状态的请求—响应协议（Stateless）。**

其主要目的是解决 MCP 在大规模生产环境中的扩展性、可靠性、安全性和部署复杂度问题。

## 之前的 MCP 出现了什么问题？

### 1.有状态连接导致服务器难以扩展

这是本次更新最主要的原因。

假设你开发了一个 GitHub MCP Server，最初只有一个人使用，此时一台服务器完全足够。

但是当用户数量增长到几十万时，就需要部署多个服务器实例来分担请求。

旧版 MCP 在建立连接时需要进行初始化，服务器可以生成一个 `Session ID`，用于维护通信会话。

问题在于，如果会话状态保存在服务器 A 的内存中，那么后续请求就不能随意交给服务器 B。

![[Pasted image 20261210092843.png]]
![[Pasted image 20261210092854.png]]

旧架构容易产生以下问题：

|问题|原因|
|---|---|
|扩展困难|请求可能需要绑定特定服务器|
|容错性差|服务器崩溃可能导致会话状态丢失|
|部署复杂|可能需要 Redis 等共享会话存储|
|资源消耗|某些交互需要长期保持通信流|
|路由困难|网关需要解析 JSON 请求体才能识别具体工具|
这些问题早在 2025 年 12 月的官方通信架构改进路线图中就已经被明确提出。

需要说明的是，旧版已经允许一些无状态实现，并不是所有旧 MCP Server 都存在上述问题。新版将无状态设计统一到了协议层。

## 这次具体进行了哪些更新

### 1.移除初始化握手和协议会话

旧版 MCP 调用流程：

![464](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20258%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%225%22%20y%3D%225%22%20width%3D%22110%22%20height%3D%2230%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%2260%22%20y%3D%2224%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EMCP%20Client%3C%2Ftext%3E%3Cline%20x1%3D%2260%22%20x2%3D%2260%22%20y1%3D%2235%22%20y2%3D%22250%22%20stroke%3D%22%2394a3b8%22%20stroke-dasharray%3D%224%204%22%2F%3E%3Crect%20x%3D%22225%22%20y%3D%225%22%20width%3D%22110%22%20height%3D%2230%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22280%22%20y%3D%2224%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EMCP%20Server%3C%2Ftext%3E%3Cline%20x1%3D%22280%22%20x2%3D%22280%22%20y1%3D%2235%22%20y2%3D%22250%22%20stroke%3D%22%2394a3b8%22%20stroke-dasharray%3D%224%204%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2257%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Einitialize%3C%2Ftext%3E%3Cpath%20d%3D%22M60%2065%20H280%20M274%2061%20L280%2065%20L274%2069%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2292%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E5%8D%8F%E8%AE%AE%E7%89%88%E6%9C%AC%E3%80%81%E8%83%BD%E5%8A%9B%E3%80%81%E5%8F%AF%E9%80%89%20Session%20ID%3C%2Ftext%3E%3Cpath%20d%3D%22M280%20100%20H60%20M66%2096%20L60%20100%20L66%20104%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22127%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Enotifications%2Finitialized%3C%2Ftext%3E%3Cpath%20d%3D%22M60%20135%20H280%20M274%20131%20L280%20135%20L274%20139%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22162%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Etools%2Flist%3C%2Ftext%3E%3Cpath%20d%3D%22M60%20170%20H280%20M274%20166%20L280%20170%20L274%20174%22%20stroke%3D%22%2364748b%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22197%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E8%BF%94%E5%9B%9E%E5%B7%A5%E5%85%B7%E5%AE%9A%E4%B9%89%3C%2Ftext%3E%3Cpath%20d%3D%22M280%20205%20H60%20M66%20201%20L60%20205%20L66%20209%22%20stroke%3D%22%2364748b%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22232%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Etools%2Fcall%3C%2Ftext%3E%3Cpath%20d%3D%22M60%20240%20H280%20M274%20236%20L280%20240%20L274%20244%22%20stroke%3D%22%2364748b%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3C%2Fsvg%3E)

旧版必须要先完成初始化握手

![464](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20188%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%225%22%20y%3D%225%22%20width%3D%22110%22%20height%3D%2230%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%2260%22%20y%3D%2224%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EMCP%20Client%3C%2Ftext%3E%3Cline%20x1%3D%2260%22%20x2%3D%2260%22%20y1%3D%2235%22%20y2%3D%22180%22%20stroke%3D%22%2394a3b8%22%20stroke-dasharray%3D%224%204%22%2F%3E%3Crect%20x%3D%22225%22%20y%3D%225%22%20width%3D%22110%22%20height%3D%2230%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22280%22%20y%3D%2224%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EMCP%20Server%3C%2Ftext%3E%3Cline%20x1%3D%22280%22%20x2%3D%22280%22%20y1%3D%2235%22%20y2%3D%22180%22%20stroke%3D%22%2394a3b8%22%20stroke-dasharray%3D%224%204%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2257%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Eserver%2Fdiscover%EF%BC%88%E5%8F%AF%E9%80%89%EF%BC%89%3C%2Ftext%3E%3Cpath%20d%3D%22M60%2065%20H280%20M274%2061%20L280%2065%20L274%2069%22%20stroke%3D%22%2394a3b8%22%20stroke-dasharray%3D%224%204%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2296%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Etools%2Flist%3C%2Ftext%3E%3Cpath%20d%3D%22M60%20104%20H280%20M274%20100%20L280%20104%20L274%20108%22%20stroke%3D%22%2316a34a%22%20stroke-dasharray%3D%22%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22131%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E8%BF%94%E5%9B%9E%E5%B7%A5%E5%85%B7%E5%AE%9A%E4%B9%89%3C%2Ftext%3E%3Cpath%20d%3D%22M280%20139%20H60%20M66%20135%20L60%20139%20L66%20143%22%20stroke%3D%22%2316a34a%22%20stroke-dasharray%3D%22%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22166%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Etools%2Fcall%3C%2Ftext%3E%3Cpath%20d%3D%22M60%20174%20H280%20M274%20170%20L280%20174%20L274%20178%22%20stroke%3D%22%2316a34a%22%20stroke-dasharray%3D%22%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3C%2Fsvg%3E)

新版可以直接发送请求，每次请求携带必要的协议信息

原来的 `initialize` 和 `notifications/initialized` 被移除，取而代之的是可选的 `server/discover`。

协议版本、客户端能力等信息现在通过每次请求中的 `_meta` 传递。

但是这里有一个非常重要的区别：

**MCP 无状态，不等于 Agent 没有记忆，也不等于 MCP Server 不能保存数据。**

例如，一个浏览器 MCP Server 可以提供：

```python
browser_id = create_browser()

open_page(browser_id, "https://example.com")

close_browser(browser_id)
```

浏览器状态仍然可以保存在服务器中，只是通过显式的 `browser_id` 管理，而不是隐式绑定在 MCP 通信会话上。

### 2.MRTR：多轮请求响应机制

Multi Round-Trip Requests，用于解决 MCP Server 在执行工具期间需要向用户索取额外信息的问题。

例如，Agent 调用一个购买工具，但 Server 发现缺少收货地址。

![464](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20190%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%227%22%20y%3D%225%22%20width%3D%2296%22%20height%3D%2227%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%2255%22%20y%3D%2222%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EClient%3C%2Ftext%3E%3Cline%20x1%3D%2255%22%20x2%3D%2255%22%20y1%3D%2232%22%20y2%3D%22183%22%20stroke%3D%22%2394a3b8%22%20stroke-dasharray%3D%224%204%22%2F%3E%3Crect%20x%3D%22237%22%20y%3D%225%22%20width%3D%2296%22%20height%3D%2227%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22285%22%20y%3D%2222%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EServer%3C%2Ftext%3E%3Cline%20x1%3D%22285%22%20x2%3D%22285%22%20y1%3D%2232%22%20y2%3D%22183%22%20stroke%3D%22%2394a3b8%22%20stroke-dasharray%3D%224%204%22%2F%3E%3Crect%20x%3D%22278%22%20y%3D%2255%22%20width%3D%2214%22%20height%3D%22120%22%20rx%3D%223%22%20fill%3D%22%23d97706%22%20fill-opacity%3D%22.23%22%20stroke%3D%22%23d97706%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2248%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Etools%2Fcall%3C%2Ftext%3E%3Cpath%20d%3D%22M55%2055%20H285%20M279%2051%20L285%2055%20L279%2059%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.4%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2285%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E5%8F%8D%E5%90%91%E8%AF%B7%E6%B1%82%EF%BC%9A%E8%AF%B7%E8%BE%93%E5%85%A5%E5%9C%B0%E5%9D%80%3C%2Ftext%3E%3Cpath%20d%3D%22M285%2092%20H55%20M61%2088%20L55%2092%20L61%2096%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.4%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22128%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E7%94%A8%E6%88%B7%E5%A1%AB%E5%86%99%E5%9C%B0%E5%9D%80%3C%2Ftext%3E%3Cpath%20d%3D%22M55%20135%20H285%20M279%20131%20L285%20135%20L279%20139%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.4%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22168%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E5%B7%A5%E5%85%B7%E6%89%A7%E8%A1%8C%E7%BB%93%E6%9E%9C%3C%2Ftext%3E%3Cpath%20d%3D%22M285%20175%20H55%20M61%20171%20L55%20175%20L61%20179%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.4%22%20fill%3D%22none%22%2F%3E%3C%2Fsvg%3E)

原始请求保持打开，Server 通过反向请求获取额外信息。

![464](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20205%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%227%22%20y%3D%225%22%20width%3D%2296%22%20height%3D%2227%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%2255%22%20y%3D%2222%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EClient%3C%2Ftext%3E%3Cline%20x1%3D%2255%22%20x2%3D%2255%22%20y1%3D%2232%22%20y2%3D%22198%22%20stroke%3D%22%2394a3b8%22%20stroke-dasharray%3D%224%204%22%2F%3E%3Crect%20x%3D%22237%22%20y%3D%225%22%20width%3D%2296%22%20height%3D%2227%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22285%22%20y%3D%2222%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3EServer%3C%2Ftext%3E%3Cline%20x1%3D%22285%22%20x2%3D%22285%22%20y1%3D%2232%22%20y2%3D%22198%22%20stroke%3D%22%2394a3b8%22%20stroke-dasharray%3D%224%204%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2248%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Etools%2Fcall%3C%2Ftext%3E%3Cpath%20d%3D%22M55%2055%20H285%20M279%2051%20L285%2055%20L279%2059%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2280%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Einput_required%3C%2Ftext%3E%3Cpath%20d%3D%22M285%2087%20H55%20M61%2083%20L55%2087%20L61%2091%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22151%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E9%87%8D%E6%96%B0%E8%AF%B7%E6%B1%82%20%2B%20inputResponses%3C%2Ftext%3E%3Cpath%20d%3D%22M55%20158%20H285%20M279%20154%20L285%20158%20L279%20162%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22187%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Ecomplete%3C%2Ftext%3E%3Cpath%20d%3D%22M285%20194%20H55%20M61%20190%20L55%20194%20L61%20198%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.5%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%228%22%20y%3D%22104%22%20width%3D%22155%22%20height%3D%2225%22%20rx%3D%224%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%2285%22%20y%3D%22120%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EClient%20%E8%8E%B7%E5%8F%96%E7%94%A8%E6%88%B7%E8%BE%93%E5%85%A5%3C%2Ftext%3E%3Ctext%20x%3D%22260%22%20y%3D%22120%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E6%97%A0%E9%9C%80%E4%BF%9D%E6%8C%81%E5%8E%9F%E8%AF%B7%E6%B1%82%3C%2Ftext%3E%3C%2Fsvg%3E)

将一次复杂的双向通信拆分为多次独立的请求与响应

这样就不需要为了等待用户输入而一直维持原来的请求。

### 3.**Tasks：标准化后台任务机制**

这个更新和你之前学习的 s10 Task System、s11 Background Tasks 很相似。

假设 MCP Server 有一个需要执行 30 分钟的工具，比如训练模型。

旧版常规工具调用：

```python
result = call_tool("train_model")

# 等待任务完成后返回结果
```

新版 Tasks 扩展：

```python
# 以下为原理伪代码

task_id = call_tool("train_model")

status = tasks_get(task_id)

# working / completed / failed
```

新版将之前的实验性 Tasks 功能重新设计为正式扩展。

主要接口包括：

|接口|作用|
|---|---|
|`tasks/get`|查询任务状态和结果|
|`tasks/update`|为运行中的任务补充输入|
|`tasks/cancel`|取消任务|

这样，Harness 和外部 MCP Server 就有了统一的异步任务管理接口。

不过，这属于可选扩展，并不是所有 MCP 客户端和 SDK 都已经实现。

### 4.工具列表缓存

这个更新与你的 s14 代码有直接关系。

假设一个 Agent 连接了 20 个 MCP Server，每个 Server 提供 50 个工具，那么就有 1000 个工具定义需要管理。

新版支持在 `tools/list` 等响应中提供缓存信息：

```JSON
{
    "ttlMs": 600000,
    "cacheScope": "private",
    "tools": [...]
}
```

这里的 `ttlMs` 表示缓存有效时间，上面的例子是 10 分钟。

新版还建议 Server 按照确定的顺序返回工具列表，有利于保持模型 API 的 Prompt Cache 命中率。

但注意，这并不意味着工具定义就不再占用模型上下文了。

### 5.**其他重要更新**

|更新|解决的问题|
|---|---|
|HTTP Header 路由|网关可以直接识别工具名和方法名，不必解析整个 JSON|
|MCP Apps|支持在 Agent 界面中呈现可交互的外部应用 UI|
|Extensions 扩展框架|新功能可以独立开发和升级，不必修改核心协议|
|OAuth 授权强化|改善身份认证安全性及企业身份系统兼容性|
|`subscriptions/listen`|统一订阅工具、资源等变更通知|
|OpenTelemetry|改善分布式调用链追踪|
|弃用机制|给开发者提供明确的功能迁移周期|
此外，Roots、Sampling、Logging 和旧版 HTTP+SSE 等功能被正式标记为弃用，但尚未全部删除。

## MCP占用大量 Token 的问题解决了吗？

实际上，这是 MCP 发展过程中另一个非常重要的问题，但它与无状态协议更新不是同一件事。

Anthropic 在 2025 年 11 月 4 日发表过一篇技术文章：[Code execution with MCP: Building more efficient agents](https://www.anthropic.com/research/code-execution-with-mcp?utm_source=chatgpt.com)。

文章指出两个问题：

- 将大量工具定义全部传入 LLM，会占用大量上下文。
- 工具之间传递的中间结果也经过 LLM，造成不必要的 Token 消耗。

解决思路是 Tool Search（按需发现工具）和 Code Execution（通过代码批量调用工具）。

![464](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20138%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%22103%22%20y%3D%225%22%20width%3D%22134%22%20height%3D%2231%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2225%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3ELLM%20%E4%B8%8A%E4%B8%8B%E6%96%87%3C%2Ftext%3E%3Cpath%20d%3D%22M44%2084%20L170%2037%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%227%22%20y%3D%2284%22%20width%3D%2274%22%20height%3D%2238%22%20rx%3D%225%22%20fill%3D%22%23d97706%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%23d97706%22%2F%3E%3Ctext%20x%3D%2244%22%20y%3D%22107%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E5%B7%A5%E5%85%B7%E7%BB%84%201%3C%2Ftext%3E%3Cpath%20d%3D%22M128%2084%20L170%2037%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%2291%22%20y%3D%2284%22%20width%3D%2274%22%20height%3D%2238%22%20rx%3D%225%22%20fill%3D%22%23d97706%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%23d97706%22%2F%3E%3Ctext%20x%3D%22128%22%20y%3D%22107%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E5%B7%A5%E5%85%B7%E7%BB%84%202%3C%2Ftext%3E%3Cpath%20d%3D%22M212%2084%20L170%2037%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%22175%22%20y%3D%2284%22%20width%3D%2274%22%20height%3D%2238%22%20rx%3D%225%22%20fill%3D%22%23d97706%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%23d97706%22%2F%3E%3Ctext%20x%3D%22212%22%20y%3D%22107%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E5%B7%A5%E5%85%B7%E7%BB%84%203%3C%2Ftext%3E%3Cpath%20d%3D%22M296%2084%20L170%2037%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%22259%22%20y%3D%2284%22%20width%3D%2274%22%20height%3D%2238%22%20rx%3D%225%22%20fill%3D%22%23d97706%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%23d97706%22%2F%3E%3Ctext%20x%3D%22296%22%20y%3D%22107%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E5%B7%A5%E5%85%B7%E7%BB%84%204%3C%2Ftext%3E%3Crect%20x%3D%22108%22%20y%3D%2251%22%20width%3D%22124%22%20height%3D%2220%22%20rx%3D%223%22%20fill%3D%22%23d97706%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2265%22%20font-size%3D%2211%22%20text-anchor%3D%22middle%22%20fill%3D%22%23fff%22%3E%E5%8A%A0%E8%BD%BD%E5%85%A8%E9%83%A8%E5%B7%A5%E5%85%B7%E5%AE%9A%E4%B9%89%3C%2Ftext%3E%3C%2Fsvg%3E)
![464](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20183%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%22103%22%20y%3D%225%22%20width%3D%22134%22%20height%3D%2231%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2225%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%3ELLM%20%E4%B8%8A%E4%B8%8B%E6%96%87%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2036%20V65%22%20stroke%3D%22%2316a34a%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%2285%22%20y%3D%2265%22%20width%3D%22170%22%20height%3D%2236%22%20rx%3D%225%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2280%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E5%B7%A5%E5%85%B7%E6%90%9C%E7%B4%A2%20%2F%20%E4%BB%A3%E7%A0%81%E6%89%A7%E8%A1%8C%E7%8E%AF%E5%A2%83%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%2294%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E6%8C%89%E4%BB%BB%E5%8A%A1%E9%80%89%E6%8B%A9%E5%B7%A5%E5%85%B7%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20101%20L44%20137%22%20stroke%3D%22%2394a3b8%22%20stroke-dasharray%3D%224%204%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%227%22%20y%3D%22137%22%20width%3D%2274%22%20height%3D%2238%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2394a3b8%22%2F%3E%3Ctext%20x%3D%2244%22%20y%3D%22160%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E5%B7%A5%E5%85%B7%E7%BB%84%201%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20101%20L128%20137%22%20stroke%3D%22%2316a34a%22%20stroke-dasharray%3D%22%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%2291%22%20y%3D%22137%22%20width%3D%2274%22%20height%3D%2238%22%20rx%3D%225%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%22128%22%20y%3D%22160%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E5%B7%A5%E5%85%B7%E7%BB%84%202%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20101%20L212%20137%22%20stroke%3D%22%2394a3b8%22%20stroke-dasharray%3D%224%204%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%22175%22%20y%3D%22137%22%20width%3D%2274%22%20height%3D%2238%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2394a3b8%22%2F%3E%3Ctext%20x%3D%22212%22%20y%3D%22160%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E5%B7%A5%E5%85%B7%E7%BB%84%203%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20101%20L296%20137%22%20stroke%3D%22%2394a3b8%22%20stroke-dasharray%3D%224%204%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%22259%22%20y%3D%22137%22%20width%3D%2274%22%20height%3D%2238%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2394a3b8%22%2F%3E%3Ctext%20x%3D%22296%22%20y%3D%22160%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3E%E5%B7%A5%E5%85%B7%E7%BB%84%204%3C%2Ftext%3E%3C%2Fsvg%3E)

**这属于 Harness 层的优化，而不是新版 MCP 协议强制要求的功能。**

## 新版MCP对我目前代码的影响

你现在的 s14 代码中：

```python
while True:
    tools, handlers = assemble_tool_pool()

    response = client.messages.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        ...
    )
```

每次 Agent Loop 循环，都会将已经连接的 MCP 工具定义提供给 LLM。

如果要将这份教学代码升级为更加成熟的架构，我认为可以从以下几个方面入手：

| 模块             | 当前 s14       | 改进方向               |
| -------------- | ------------ | ------------------ |
| MCP Client     | 模拟 Python 对象 | 接入官方 Python SDK v2 |
| Tool Discovery | 连接后读取全部工具    | 工具目录缓存             |
| Tool Pool      | 暴露所有已连接工具    | 按需加载、Tool Search   |
| Tool Execution | 同步函数执行       | 支持异步 Tasks         |
| Context        | 工具结果直接返回 LLM | 通过代码过滤中间结果         |
| Permission     | 本地 Hook      | 保留 Hook，增加外部身份认证授权 |

Python SDK v2 也简化了客户端的实现，使用统一的 `Client` 对象，并支持与旧协议服务器进行版本协商。

## 总结

MCP 目前的架构演进可以分成三个方向：

![[Pasted image 20261210095148.png]]

上述三个阶段是我从 Agent 架构角度做的归纳，并非官方的版本划分。

下一次正式协议更新目前计划在 **2027 年 3 月 30 日** 发布。

如果你想进一步研究 MCP 的底层设计，推荐阅读这三份官方资料：

- [2026-07-28 正式更新公告](https://blog.modelcontextprotocol.io/posts/2026-07-28/?utm_source=chatgpt.com)
- [MCP 完整协议变更清单](https://modelcontextprotocol.io/specification/2026-07-28/changelog?utm_source=chatgpt.com)
- [MCP Python SDK v1 到 v2 迁移指南](https://py.sdk.modelcontextprotocol.io/migration/?utm_source=chatgpt.com)

对于你目前学习 Harness 架构而言，最值得深入研究的是 **Stateless、Tool Search 和 Tasks**，它们分别对应分布式通信、上下文管理和异步任务管理三个核心问题。

