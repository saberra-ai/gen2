package main

import (
	"fmt"
	gen2 "github.com/saberra-ai/gen2/bindings/gen2-go"
	"os"
)

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}
func main() {
	m := must(gen2.Open(os.Args[1], 4096, 2048))
	defer m.Close()
	if _, err := m.NewSession(); err != gen2.Idle {
		panic("expected idle")
	}
	fmt.Println(must(m.Explain()))
	if err := m.Load(); err != nil {
		panic(err)
	}
	fmt.Println(must(m.LoadReport()))
	s := must(m.NewSession())
	defer s.Close()
	m.Close()
	if err := s.StartGreedy(os.Args[2], 8, 0); err != nil {
		panic(err)
	}
	if must(s.Invocation()) == 0 {
		panic("missing invocation")
	}
	for {
		e := must(s.Next())
		fmt.Println(e.JSON)
		if e.Done {
			break
		}
	}
	fmt.Println(must(s.Report()))
	fmt.Println(must(s.ExplainAnalyze()))
}
