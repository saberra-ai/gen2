package main

import (
	"bytes"
	"encoding/binary"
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
	var m *gen2.Session
	media := len(os.Args) == 5
	if media {
		m = must(gen2.OpenProjector(os.Args[1], os.Args[3], 6144, 2048))
	} else {
		m = must(gen2.Open(os.Args[1], 4096, 2048))
	}
	defer m.Close()
	if err := m.Update(gen2.Signals{Memory: 1, Thermal: 1}); err != nil {
		panic(err)
	}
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
	if media && os.Args[2] == "--audio" {
		data := must(os.ReadFile(os.Args[4]))
		if len(data)%4 != 0 {
			panic("invalid PCM size")
		}
		pcm := make([]float32, len(data)/4)
		if err := binary.Read(bytes.NewReader(data), binary.LittleEndian, pcm); err != nil {
			panic(err)
		}
		if err := s.StartMedia(32, gen2.Transcribe, "", "", pcm); err != nil {
			panic(err)
		}
		drain(s)
		speech := must(s.NewSession())
		defer speech.Close()
		if err := speech.StartMedia(128, gen2.Speak, "Good morning.", "", nil); err != nil {
			panic(err)
		}
		drain(speech)
		return
	}
	if media {
		if err := s.StartMedia(8, gen2.Answer, os.Args[2], os.Args[4], nil); err != nil {
			panic(err)
		}
	} else {
		if err := s.PrepareOpening(); err != nil {
			panic(err)
		}
		if err := s.Withdraw(); err != nil {
			panic(err)
		}
		if err := s.StartGreedy(os.Args[2], 8, 0); err != nil {
			panic(err)
		}
	}
	drain(s)
}

func drain(s *gen2.Session) {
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
