package main

import (
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

const pageSize = 12

type passage struct {
	Heading, Anchor, Text string
	heading, text         string
}

type article struct {
	Title, Category, Section, URL, Summary string
	Sections                               []passage
	title, meta                            string
}

type index struct {
	path string
	mu   sync.Mutex
	info os.FileInfo
	docs []article
}

// Deployments replace the current symlink. Each request reads one immutable snapshot.
func (idx *index) snapshot() ([]article, error) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	info, err := os.Stat(idx.path)
	if err != nil {
		return nil, err
	}
	if idx.info != nil && os.SameFile(idx.info, info) && idx.info.ModTime().Equal(info.ModTime()) {
		return idx.docs, nil
	}
	data, err := os.ReadFile(idx.path)
	if err != nil {
		return nil, err
	}
	var docs []article
	if err := json.Unmarshal(data, &docs); err != nil {
		return nil, err
	}
	if len(docs) == 0 {
		return nil, errors.New("empty search index")
	}
	for i := range docs {
		d := &docs[i]
		if d.Title == "" || !strings.HasPrefix(d.URL, "/") || strings.HasPrefix(d.URL, "//") || strings.Contains(d.URL, `\`) {
			return nil, errors.New("invalid article title or URL")
		}
		d.title = strings.ToLower(d.Title)
		d.meta = strings.ToLower(d.Category + " " + d.Section + " " + d.Summary)
		for j := range d.Sections {
			p := &d.Sections[j]
			p.heading = strings.ToLower(p.Heading)
			p.text = strings.ToLower(p.Text)
		}
	}
	idx.info, idx.docs = info, docs
	return docs, nil
}

type hit struct {
	article *article
	part    *passage
	score   int
	offset  int
}

// All terms must occur in the same article. Prefer sections with co-located matches.
func match(d *article, terms []string) (hit, bool) {
	h := hit{article: d}
	if len(terms) == 0 {
		return h, true
	}
	weights := make([]int, len(terms))
	for i, term := range terms {
		if strings.Contains(d.title, term) {
			weights[i] = 15
		} else if strings.Contains(d.meta, term) {
			weights[i] = 4
		}
	}
	best := 0
	for i := range d.Sections {
		p := &d.Sections[i]
		strength, offset := 0, -1
		for j, term := range terms {
			if strings.Contains(p.heading, term) {
				strength += 2
				weights[j] = max(weights[j], 7)
			}
			if pos := strings.Index(p.text, term); pos >= 0 {
				strength++
				weights[j] = max(weights[j], 1)
				if offset < 0 {
					offset = pos
				}
			}
		}
		if strength > best {
			best, h.part, h.offset = strength, p, max(offset, 0)
		}
	}
	for _, w := range weights {
		if w == 0 {
			return hit{}, false
		}
		h.score += w
	}
	h.score += best
	return h, true
}

// Match offsets refer to lowercased text, whose UTF-8 byte lengths can differ.
func excerpt(text string, at int) string {
	start, end := 0, len(text)
	first := max(0, at-40)
	n := 0
	for i := range text {
		if n == first {
			start = i
		}
		if n == first+160 {
			end = i
			break
		}
		n++
	}
	s := strings.TrimSpace(text[start:end])
	if start > 0 {
		s = "…" + s
	}
	if end < len(text) {
		s += "…"
	}
	return s
}

func (h hit) result() map[string]string {
	d := h.article
	url, heading, snippet := d.URL, "", excerpt(d.Summary, 0)
	if p := h.part; p != nil {
		heading = p.Heading
		if p.Anchor != "" {
			url = strings.SplitN(url, "#", 2)[0] + "#" + p.Anchor
		}
		if p.Text != "" {
			snippet = excerpt(p.Text, utf8.RuneCountInString(p.text[:h.offset]))
		}
	}
	return map[string]string{"title": d.Title, "section": d.Section, "category": d.Category,
		"url": url, "heading": heading, "snippet": snippet}
}

func (idx *index) serve(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	docs, err := idx.snapshot()
	if err != nil {
		log.Printf("reload index: %v", err)
		http.Error(w, "search unavailable", http.StatusServiceUnavailable)
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	if r.URL.Path == "/api/health" {
		json.NewEncoder(w).Encode(map[string]int{"articles": len(docs)})
		return
	}
	query := r.URL.Query()
	q, category := query.Get("q"), query.Get("category")
	terms := strings.Fields(strings.ToLower(q))
	page := 1
	if raw := query.Get("page"); raw != "" {
		page, err = strconv.Atoi(raw)
	}
	if err != nil || page < 1 || page > 1_000_000 || len(terms) > 12 || utf8.RuneCountInString(q) > 128 {
		http.Error(w, "invalid query", http.StatusBadRequest)
		return
	}
	var hits []hit
	for i := range docs {
		d := &docs[i]
		if category != "" && category != d.Category {
			continue
		}
		if h, ok := match(d, terms); ok {
			hits = append(hits, h)
		}
	}
	slices.SortStableFunc(hits, func(a, b hit) int { return b.score - a.score })
	results := make([]map[string]string, 0, pageSize)
	start := min((page-1)*pageSize, len(hits))
	for _, h := range hits[start:min(start+pageSize, len(hits))] {
		results = append(results, h.result())
	}
	json.NewEncoder(w).Encode(map[string]any{"total": len(hits), "page": page, "results": results})
}

func (idx *index) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/health", idx.serve)
	mux.HandleFunc("GET /api/search", idx.serve)
	return mux
}

func main() {
	path := os.Getenv("INDEX_PATH")
	if path == "" {
		path = "../docs/search-full.json"
	}
	idx := &index{path: path}
	docs, err := idx.snapshot()
	if err != nil {
		log.Fatal(err)
	}
	addr := os.Getenv("ADDR")
	if addr == "" {
		addr = "127.0.0.1:3000"
	}
	srv := http.Server{Addr: addr, Handler: idx.routes(), ReadHeaderTimeout: 5 * time.Second,
		WriteTimeout: 10 * time.Second, IdleTimeout: 30 * time.Second}
	log.Printf("search ready on %s (%d articles)", addr, len(docs))
	log.Fatal(srv.ListenAndServe())
}
