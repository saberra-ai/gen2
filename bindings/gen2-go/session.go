// Package gen2 provides one consumer per local inference session.
package gen2

/*
#cgo CFLAGS: -I${SRCDIR}/../gen2-ffi/include
#cgo LDFLAGS: -lgen2_ffi
#include "gen2.h"
#include <stdlib.h>
typedef gen2_result (*reader)(uint64_t, char*, size_t);
static gen2_result read_json(reader fn, uint64_t handle, char *buf, size_t cap) {
    return fn(handle, buf, cap);
}
*/
import "C"
import (
	"fmt"
	"strings"
	"sync/atomic"
	"unsafe"
)

type Status int32

func (s Status) Error() string { return fmt.Sprintf("Gen2 status %d", s) }

const Idle Status = C.GEN2_IDLE

type Session struct{ handle atomic.Uint64 }
type Event struct {
	JSON string
	Done bool
}

func check(r C.gen2_result) error {
	if r.code != C.GEN2_OK {
		return Status(r.code)
	}
	return nil
}

func session(r C.gen2_result) (*Session, error) {
	if err := check(r); err != nil {
		return nil, err
	}
	s := new(Session)
	s.handle.Store(uint64(r.value))
	return s, nil
}

func (s *Session) id() C.uint64_t { return C.uint64_t(s.handle.Load()) }

func Open(path string, budgetMB uint64, context uint32) (*Session, error) {
	return open(path, budgetMB, context, false)
}

func OpenCatalog(json string, budgetMB uint64, context uint32) (*Session, error) {
	return open(json, budgetMB, context, true)
}

func open(model string, budgetMB uint64, context uint32, catalog bool) (*Session, error) {
	if C.gen2_abi_version() != 1 || C.gen2_v1_schema_version() != 1 || strings.IndexByte(model, 0) >= 0 {
		return nil, Status(C.GEN2_INVALID)
	}
	path := C.CString(model)
	defer C.free(unsafe.Pointer(path))
	if catalog {
		return session(C.gen2_v1_open_catalog(path, C.uint64_t(budgetMB), C.uint32_t(context)))
	}
	return session(C.gen2_v1_open(path, C.uint64_t(budgetMB), C.uint32_t(context)))
}

func (s *Session) Close() error {
	if id := s.handle.Swap(0); id != 0 {
		return check(C.gen2_v1_close(C.uint64_t(id)))
	}
	return nil
}

func (s *Session) Load() error                   { return check(C.gen2_v1_load(s.id())) }
func (s *Session) NewSession() (*Session, error) { return session(C.gen2_v1_new_session(s.id())) }

func (s *Session) Start(prompt string, tokens uint32) error {
	return s.start(prompt, tokens, false, 0)
}
func (s *Session) StartGreedy(prompt string, tokens, lookupUS uint32) error {
	return s.start(prompt, tokens, true, lookupUS)
}
func (s *Session) start(prompt string, tokens uint32, greedy bool, lookupUS uint32) error {
	if strings.IndexByte(prompt, 0) >= 0 {
		return Status(C.GEN2_INVALID)
	}
	p := C.CString(prompt)
	defer C.free(unsafe.Pointer(p))
	if greedy {
		return check(C.gen2_v1_start_greedy(s.id(), p, C.uint32_t(tokens), C.uint32_t(lookupUS)))
	}
	return check(C.gen2_v1_start(s.id(), p, C.uint32_t(tokens)))
}
func (s *Session) Invocation() (uint64, error) {
	r := C.gen2_v1_invocation(s.id())
	return uint64(r.value), check(r)
}
func (s *Session) Cancel(token uint64) error {
	return check(C.gen2_v1_cancel_invocation(s.id(), C.uint64_t(token)))
}

func (s *Session) read(fn unsafe.Pointer) (string, error) {
	buf := make([]byte, 256)
	for {
		r := C.read_json(C.reader(fn), s.id(), (*C.char)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)))
		if r.code == C.GEN2_SHORT {
			buf = make([]byte, r.value)
			continue
		}
		if r.code == C.GEN2_EVENT || r.code == C.GEN2_DONE || r.code == C.GEN2_OK {
			return string(buf[:r.value-1]), check(r)
		}
		return "", Status(r.code)
	}
}

func (s *Session) Explain() (string, error)        { return s.read(C.gen2_v1_explain) }
func (s *Session) LoadReport() (string, error)     { return s.read(C.gen2_v1_load_report) }
func (s *Session) Report() (string, error)         { return s.read(C.gen2_v1_report) }
func (s *Session) ExplainAnalyze() (string, error) { return s.read(C.gen2_v1_explain_analyze) }
func (s *Session) Next() (Event, error) {
	for {
		json, status := s.read(C.gen2_v1_poll)
		switch status {
		case Status(C.GEN2_DONE), Status(C.GEN2_EVENT):
			return Event{json, status == Status(C.GEN2_DONE)}, nil
		case Status(C.GEN2_PENDING):
			wait := C.gen2_v1_wait(s.id(), 250)
			if wait.code != C.GEN2_PENDING && wait.code != C.GEN2_OK {
				return Event{}, Status(wait.code)
			}
		default:
			return Event{}, status
		}
	}
}

type Signals struct {
	Memory, Thermal                 uint32
	PowerSaving, Background, Paused bool
}

func (s *Session) Update(sample Signals) error {
	flag := func(on bool) C.uint32_t {
		if on {
			return 1
		}
		return 0
	}
	return check(C.gen2_v1_signals(s.id(), C.gen2_host_signals{
		memory: C.uint32_t(sample.Memory), thermal: C.uint32_t(sample.Thermal),
		power_saving: flag(sample.PowerSaving), foreground: flag(!sample.Background), paused: flag(sample.Paused),
	}))
}

func (s *Session) PrepareMessage(prompt string) error {
	if strings.IndexByte(prompt, 0) >= 0 {
		return Status(C.GEN2_INVALID)
	}
	text := C.CString(prompt)
	defer C.free(unsafe.Pointer(text))
	return check(C.gen2_v1_prepare_message(s.id(), text))
}
func (s *Session) PrepareOpening() error        { return check(C.gen2_v1_prepare_opening(s.id())) }
func (s *Session) Preparation() (string, error) { return s.read(C.gen2_v1_preparation) }
func (s *Session) Withdraw() error              { return check(C.gen2_v1_withdraw(s.id())) }

func OpenProjector(model, projector string, budgetMB uint64, context uint32) (*Session, error) {
	if C.gen2_abi_version() != 1 || C.gen2_v1_schema_version() != 1 || strings.IndexByte(model, 0) >= 0 || strings.IndexByte(projector, 0) >= 0 {
		return nil, Status(C.GEN2_INVALID)
	}
	path, proj := C.CString(model), C.CString(projector)
	defer C.free(unsafe.Pointer(path))
	defer C.free(unsafe.Pointer(proj))
	return session(C.gen2_v1_open_projector(path, proj, C.uint64_t(budgetMB), C.uint32_t(context)))
}

type MediaMode uint32

const (
	Answer     MediaMode = C.GEN2_MEDIA_ANSWER
	Transcribe MediaMode = C.GEN2_MEDIA_TRANSCRIBE
	Speak      MediaMode = C.GEN2_MEDIA_SPEAK
)

func (s *Session) StartMedia(tokens uint32, mode MediaMode, prompt, image string, pcm []float32) error {
	if strings.IndexByte(prompt, 0) >= 0 || strings.IndexByte(image, 0) >= 0 {
		return Status(C.GEN2_INVALID)
	}
	var text, path *C.char
	if mode != Transcribe || prompt != "" {
		text = C.CString(prompt)
		defer C.free(unsafe.Pointer(text))
	}
	if image != "" {
		path = C.CString(image)
		defer C.free(unsafe.Pointer(path))
	}
	var data *C.float
	if len(pcm) > 0 {
		data = (*C.float)(unsafe.Pointer(&pcm[0]))
	}
	return check(C.gen2_v1_start_media(s.id(), text, path, data, C.size_t(len(pcm)), C.uint32_t(mode), C.uint32_t(tokens)))
}
