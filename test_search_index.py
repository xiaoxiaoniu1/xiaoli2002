import unittest
from types import SimpleNamespace

from search_index import full_records


class SearchIndexTests(unittest.TestCase):
    def article(self, markup):
        note = SimpleNamespace(
            title="笔记", category=SimpleNamespace(name="课程"), section_label="数据库",
            url_rel="courses/db/", summary="公开摘要", html=markup, body="private source",
        )
        return full_records([note], [], "/blog/")[0]

    def test_full_text_code_and_original_anchors(self):
        lead = "前言" * 400
        record = self.article(
            f'<p>{lead}</p><h2 id="事务">事务<a class="heading-anchor">#</a></h2>'
            '<p><strong>事务</strong>隔离<br>BaseModel</p>'
            '<h4 id="事务-2"><code>事务</code></h4>'
            '<div class="code-bar"><button>复制</button></div>'
            '<pre><code>list_events(&quot;x&quot;) &lt; 3</code></pre>'
        )
        self.assertEqual(record["url"], "/blog/courses/db/")
        self.assertEqual(record["sections"], [
            dict(heading="", anchor="", text=lead),
            dict(heading="事务", anchor="事务", text="事务隔离 BaseModel"),
            dict(heading="事务", anchor="事务-2", text='list_events("x") < 3'),
        ])

    def test_only_public_text(self):
        record = self.article(
            '<nav>目录</nav><div hidden><img src="local"><b>隐藏</b></div>'
            '<script>secret</script><span aria-hidden="true">标签</span>'
            '<a href="file:///Users/local/test">公开</a><p>/Users/local/private.md</p>'
        )
        self.assertEqual(record["sections"], [dict(heading="", anchor="", text="公开")])

    def test_tool_url_already_has_fragment(self):
        tool = dict(title="工具", category="工具箱", section="用法", url="/blog/skills/#skill-test",
                    summary="说明", text="使用方法")
        record, = full_records([], iter([tool]), "/blog/")
        self.assertEqual(record["url"], tool["url"])
        self.assertEqual(record["sections"][0]["text"], tool["text"])
