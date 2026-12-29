package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func request(t *testing.T, handler http.Handler, method, url string, status int) []byte {
	t.Helper()
	w := httptest.NewRecorder()
	handler.ServeHTTP(w, httptest.NewRequest(method, url, nil))
	if w.Code != status {
		t.Fatalf("%s %s: %d, %s", method, url, w.Code, w.Body.String())
	}
	return w.Body.Bytes()
}

func TestSearch(t *testing.T) {
	docs := []article{
		{Title: "CS329Z", Category: "课程", URL: "/cs329z/", Sections: []passage{
			{Text: "BaseModel"},
			{Heading: "类型", Anchor: "类型", Text: strings.Repeat("中文İ", 500) + "事务隔离 BaseModel list_events"},
		}},
		{Title: "BaseModel", Category: "论文", URL: "/paper/"},
	}
	for i := 0; i < 12; i++ {
		docs = append(docs, article{Title: "课程介绍", Category: "课程", URL: fmt.Sprintf("/lessons/%d/", i)})
	}
	path := filepath.Join(t.TempDir(), "index.json")
	data, err := json.Marshal(docs)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	handler := (&index{path: path}).routes()
	search := func(q string, total, count int) []map[string]string {
		t.Helper()
		data := request(t, handler, "GET", "/api/search?"+q, 200)
		var response struct {
			Total   int
			Results []map[string]string
		}
		if err := json.Unmarshal(data, &response); err != nil || response.Total != total || response.Results == nil || len(response.Results) != count {
			t.Fatalf("%s: %s", q, data)
		}
		return response.Results
	}
	if got := search("q=basemodel", 2, 2); got[0]["url"] != "/paper/" {
		t.Fatal(got)
	}
	got := search("q=CS329Z+事务隔离+LIST_EVENTS&category=课程", 1, 1)[0]
	if got["url"] != "/cs329z/#类型" || got["heading"] != "类型" || !strings.Contains(got["snippet"], "BaseModel list_events") {
		t.Fatal(got)
	}
	search("q=事务隔离&category=论文", 0, 0)
	search("", 14, 12)
	search("category=课程&page=2", 13, 1)
	search("page=3", 14, 0)
	request(t, handler, "GET", "/api/search?page=-1", 400)
	request(t, handler, "GET", "/api/search?q="+strings.Repeat("a", 129), 400)
	request(t, handler, "POST", "/api/search", 405)
}

func TestReleaseSwap(t *testing.T) {
	dir := t.TempDir()
	link := filepath.Join(dir, "current")
	handler := (&index{path: link}).routes()
	swap := func(name, body string, status int) string {
		t.Helper()
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(path, link+".next"); err != nil {
			t.Fatal(err)
		}
		if err := os.Rename(link+".next", link); err != nil {
			t.Fatal(err)
		}
		return strings.TrimSpace(string(request(t, handler, "GET", "/api/health", status)))
	}
	if got := swap("first", `[{"title":"A","url":"/a/"}]`, 200); got != `{"articles":1}` {
		t.Fatal(got)
	}
	swap("bad", `[]`, 503)
	if got := swap("second", `[{"title":"B","url":"/b/"}]`, 200); got != `{"articles":1}` {
		t.Fatal(got)
	}
	if !strings.Contains(string(request(t, handler, "GET", "/api/search", 200)), `"url":"/b/"`) {
		t.Fatal("old release still visible")
	}
}
