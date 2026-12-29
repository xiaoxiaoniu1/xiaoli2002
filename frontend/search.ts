import { createApp, h, onMounted, ref, watch } from 'vue'

type Note = { title: string; category: string; section: string; url: string }
type Entry = Note & { text: string; summary: string; headings?: string[] }
type Hit = Note & { heading?: string; snippet: string }
type Results = { results: Hit[]; total: number }

const base = document.body.dataset.base || '/'
const categories = ['', '课程与学习笔记', '项目笔记', '论文', '算法', '工具箱']
const labels = ['全部', '课程', '项目', '论文', '算法', '工具箱']
const pageSize = 12
let index: Entry[] | undefined

async function readJSON(path: string, signal: AbortSignal) {
  const response = await fetch(path, { signal })
  if (!response.ok) throw new Error(String(response.status))
  return response.json()
}

async function localSearch(q: string, category: string, page: number, signal: AbortSignal): Promise<Results> {
  const entries: Entry[] = index ??= await readJSON(base + 'search-index.json', signal)
  const terms = q.toLowerCase().split(/\s+/)
  const matches = entries.filter(e => !category || e.category === category).map(e => {
    const fields = [e.title, e.section, e.category, ...(e.headings || []), e.text, e.summary]
    const text = fields.join(' ').toLowerCase()
    const title = e.title.toLowerCase()
    const score = terms.filter(t => title.includes(t)).length
    return { e, score, matched: terms.every(t => text.includes(t)) }
  }).filter(m => m.matched).sort((a, b) => b.score - a.score)
  const results = matches.slice((page - 1) * pageSize, page * pageSize).map(({ e }) => {
    const pos = e.text.toLowerCase().indexOf(terms[0])
    const start = Math.max(0, pos - 32)
    return { ...e, snippet: pos < 0 ? e.summary : (start ? '…' : '') + e.text.slice(start, start + 100) }
  })
  return { total: matches.length, results }
}

createApp({
  setup() {
    const dialog = ref<HTMLDialogElement>()
    const input = ref<HTMLInputElement>()
    const opened = ref(false)
    const query = ref('')
    const category = ref('')
    const page = ref(1)
    const active = ref(0)
    const hits = ref<Hit[]>([])
    const total = ref(0)
    const local = ref(false)
    const message = ref('')

    watch([opened, query, category, page], ([show, q, cat, num], _, cleanup) => {
      active.value = total.value = 0
      hits.value = []
      message.value = ''
      if (!show || !q) return
      if (q.split(/\s+/).length > 12) {
        message.value = '一次最多搜索 12 个关键词'
        return
      }
      message.value = '正在搜索…'
      const controller = new AbortController()
      const { signal } = controller
      const timer = window.setTimeout(async () => {
        let data: Results | undefined
        if (base === '/') {
          const params = new URLSearchParams({ q, category: cat, page: String(num) })
          try {
            data = await readJSON('/api/search?' + params, AbortSignal.any([signal, AbortSignal.timeout(4500)]))
          } catch {
            if (signal.aborted) return
          }
        }
        const fallback = !data
        try {
          data ??= await localSearch(q, cat, num, signal)
          if (signal.aborted) return
          local.value = fallback
          hits.value = data.results.filter(row => row.url.startsWith(base) && new URL(row.url, location.href).origin === location.origin)
          total.value = data.total
          message.value = hits.value.length ? '' : '未找到匹配的笔记，试试其他关键词'
        } catch {
          if (!signal.aborted) message.value = '搜索暂时不可用，请稍后重试'
        }
      }, 130)
      cleanup(() => { clearTimeout(timer); controller.abort() })
    })

    function open() {
      document.querySelector<HTMLElement>('#menuBackdrop:not([hidden])')?.click()
      dialog.value!.showModal()
      opened.value = true
      input.value!.focus()
      input.value!.select()
    }

    function remember(event: MouseEvent) {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return
      const target = event.currentTarget as HTMLAnchorElement
      if (target.pathname === location.pathname) {
        dialog.value!.close()
        return
      }
      const search = { query: query.value, category: category.value, page: page.value }
      history.replaceState({ ...history.state, search }, '')
    }

    onMounted(() => {
      document.querySelectorAll('#searchTrigger, [data-open-search]').forEach(el => el.addEventListener('click', open))
      document.addEventListener('keydown', event => {
        if (event.isComposing) return
        if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
          event.preventDefault()
          dialog.value!.open ? dialog.value!.close() : open()
        }
      })
      window.addEventListener('pageshow', () => {
        const saved = history.state?.search
        if (!saved) return
        history.replaceState({ ...history.state, search: null }, '')
        if (dialog.value!.open) return
        query.value = input.value!.value = saved.query
        category.value = saved.category
        page.value = saved.page
        open()
      })
    })

    function navigate(event: KeyboardEvent) {
      if (event.isComposing || event.keyCode === 229 || !hits.value.length) return
      const delta = event.key === 'ArrowDown' ? 1 : event.key === 'ArrowUp' ? -1 : 0
      if (!delta && event.key !== 'Enter') return
      event.preventDefault()
      active.value = (active.value + delta + hits.value.length) % hits.value.length
      const item = document.getElementById('match-' + active.value)!
      if (delta) item.scrollIntoView({ block: 'nearest' })
      else item.click()
    }

    function setQuery(event: Event) {
      if ((event as InputEvent).isComposing) return
      query.value = input.value!.value.trim()
      page.value = 1
    }

    function turn(delta: number) {
      page.value += delta
      input.value!.focus()
    }

    return () => {
      const words = query.value.split(/\s+/).map(word => word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
      const pattern = new RegExp('(' + words.join('|') + ')', 'ig')
      const mark = (text: string) => text.split(pattern).map((part, i) => i % 2 ? h('mark', part) : part)
      const pages = Math.ceil(total.value / pageSize)
      return h('dialog', {
        id: 'searchModal', ref: dialog, 'aria-label': '搜索笔记',
        onClick: (e: MouseEvent) => { if (e.target === dialog.value) dialog.value!.close() },
        onClose: () => { opened.value = dialog.value!.open },
      }, [
        h('section', [
          h('div', { class: 'search-field' }, [
            h('svg', { viewBox: '0 0 24 24', 'aria-hidden': 'true' }, [
              h('circle', { cx: 10, cy: 10, r: 7 }), h('path', { d: 'm15 15 6 6' }),
            ]),
            h('input', {
              id: 'searchInput', ref: input, autofocus: true, autocomplete: 'off', maxlength: 100,
              placeholder: '搜索笔记、章节或代码', 'aria-label': '搜索笔记、章节或代码',
              role: 'combobox', 'aria-controls': 'searchResults', 'aria-expanded': !!hits.value.length,
              'aria-activedescendant': hits.value.length ? 'match-' + active.value : undefined,
              onInput: setQuery, onCompositionend: setQuery, onKeydown: navigate,
            }),
            h('button', { 'aria-label': '关闭搜索', onClick: () => dialog.value!.close() }, [h('kbd', 'Esc')]),
          ]),
          h('div', { class: 'search-tabs', role: 'group', 'aria-label': '搜索范围' }, categories.map((cat, i) =>
            h('button', {
              'aria-pressed': category.value === cat,
              onClick: () => { category.value = cat; page.value = 1; input.value!.focus() },
            }, labels[i]),
          )),
          !query.value || message.value ? h('div', { class: 'search-empty', role: 'status' },
            message.value || '输入关键词，多个词用空格分隔') : null,
          h('div', { id: 'searchResults', role: 'listbox', 'aria-label': '搜索结果' }, hits.value.map((hit, i) =>
            h('a', {
              id: 'match-' + i, href: hit.url, class: ['search-item', { 'is-selected': active.value === i }],
              role: 'option', 'aria-selected': active.value === i, tabindex: -1, onClick: remember,
            }, [
              h('strong', mark(hit.title)),
              h('small', mark([hit.category, hit.section, hit.heading].filter(Boolean).join('  /  '))),
              hit.snippet && h('p', mark(hit.snippet)),
            ]),
          )),
          hits.value.length ? h('div', { class: 'search-foot' }, [
            h('span', { role: 'status' }, `${total.value} 条结果 · ${local.value ? '静态索引' : '全文搜索'}`),
            pages > 1 && h('button', { disabled: page.value <= 1, onClick: () => turn(-1) }, '上一页'),
            pages > 1 && h('span', `${page.value} / ${pages}`),
            pages > 1 && h('button', { disabled: page.value >= pages, onClick: () => turn(1) }, '下一页'),
          ]) : null,
        ]),
      ])
    }
  },
}).mount('#searchApp')
