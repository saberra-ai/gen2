import 'dart:convert';
import 'dart:ffi';

import 'package:ffi/ffi.dart';

part 'src/native.dart';

final class Result extends Struct {
  @Int32()
  external int code;
  @Uint64()
  external int value;

  int check() {
    if (code != 0) throw Gen2Exception(code);
    return value;
  }
}

final class Signals extends Struct {
  @Uint32()
  external int memory;
  @Uint32()
  external int thermal;
  @Uint32()
  external int powerSaving;
  @Uint32()
  external int foreground;
  @Uint32()
  external int paused;
}

class Gen2Exception implements Exception {
  final int code;
  Gen2Exception(this.code);
  @override
  String toString() => 'Gen2 status $code';
}

typedef Event = ({String json, bool done});
typedef _Reader = Result Function(int, Pointer<Uint8>, int);

Pointer<Utf8> _input(String value, Arena arena) {
  if (value.contains('\x00')) throw ArgumentError('Embedded NUL');
  return value.toNativeUtf8(allocator: arena);
}

int _uint32(int n) => RangeError.checkValueInInterval(n, 0, 0xffffffff);

enum MediaMode { answer, transcribe, speak }

class Session {
  final Native _api;
  int _id;

  Session._(this._api, this._id);

  factory Session.open(DynamicLibrary library, String model,
      {required int budgetMB,
      required int context,
      bool catalog = false,
      String? projector}) {
    final api = Native(library);
    if (api.gen2_abi_version() != 1 || api.gen2_v1_schema_version() != 1) {
      throw UnsupportedError('Gen2 requires ABI and schema v1');
    }
    if (budgetMB <= 0) throw ArgumentError('Invalid budget');
    if (projector != null) {
      if (catalog) throw ArgumentError('Cannot combine catalog and projector');
      return using((arena) => Session._(
          api,
          api
              .gen2_v1_open_projector(_input(model, arena),
                  _input(projector, arena), budgetMB, _uint32(context))
              .check()));
    }
    final open = catalog ? api.gen2_v1_open_catalog : api.gen2_v1_open;
    return using((arena) => Session._(
        api, open(_input(model, arena), budgetMB, _uint32(context)).check()));
  }

  void close() {
    if (_id != 0) {
      _api.gen2_v1_close(_id);
      _id = 0;
    }
  }

  Event _read(_Reader fn, {bool stream = false}) {
    var cap = 256;
    while (true) {
      final bytes = calloc<Uint8>(cap);
      try {
        final r = fn(_id, bytes, cap);
        if (r.code == 4) {
          cap = r.value;
        } else if (stream && r.code == 1) {
          final wait = _api.gen2_v1_wait(_id, 250);
          if (wait.code != 1) wait.check();
        } else {
          if (!stream || (r.code != 2 && r.code != 3)) r.check();
          return (
            json: utf8.decode(bytes.asTypedList(r.value - 1)),
            done: r.code == 3
          );
        }
      } finally {
        calloc.free(bytes);
      }
    }
  }

  void load() => _api.gen2_v1_load(_id).check();
  Session newSession() =>
      Session._(_api, _api.gen2_v1_new_session(_id).check());
  String explain() => _read(_api.gen2_v1_explain).json;
  String loadReport() => _read(_api.gen2_v1_load_report).json;
  String report() => _read(_api.gen2_v1_report).json;
  String explainAnalyze() => _read(_api.gen2_v1_explain_analyze).json;
  void prepareMessage(String prompt) => using((arena) =>
      _api.gen2_v1_prepare_message(_id, _input(prompt, arena)).check());
  void prepareOpening() => _api.gen2_v1_prepare_opening(_id).check();
  String preparation() => _read(_api.gen2_v1_preparation).json;
  void withdraw() => _api.gen2_v1_withdraw(_id).check();

  bool start(String prompt, int tokens,
          {bool greedy = false, int lookupUs = 0}) =>
      using((arena) {
        final text = _input(prompt, arena);
        final r = greedy
            ? _api.gen2_v1_start_greedy(
                _id, text, _uint32(tokens), _uint32(lookupUs))
            : _api.gen2_v1_start(_id, text, _uint32(tokens));
        return r.check() != 0;
      });

  void update(
          {int memory = 0,
          int thermal = 0,
          bool powerSaving = false,
          bool foreground = true,
          bool paused = false}) =>
      using((arena) {
        final sample = arena<Signals>().ref
          ..memory = _uint32(memory)
          ..thermal = _uint32(thermal)
          ..powerSaving = powerSaving ? 1 : 0
          ..foreground = foreground ? 1 : 0
          ..paused = paused ? 1 : 0;
        _api.gen2_v1_signals(_id, sample).check();
      });

  void startMedia(int tokens,
          {MediaMode mode = MediaMode.answer,
          String? prompt,
          String? image,
          List<double>? pcm}) =>
      using((arena) {
        final samples = pcm?.length ?? 0;
        Pointer<Float> data = nullptr;
        if (pcm != null) {
          RangeError.checkValueInInterval(samples, 320, 3072000);
          data = arena<Float>(samples);
          data.asTypedList(samples).setAll(0, pcm);
        }
        _api
            .gen2_v1_start_media(
                _id,
                prompt == null ? nullptr : _input(prompt, arena),
                image == null ? nullptr : _input(image, arena),
                data,
                samples,
                mode.index,
                _uint32(tokens))
            .check();
      });

  int invocation() => _api.gen2_v1_invocation(_id).check();
  void cancel(int token) => _api.gen2_v1_cancel_invocation(_id, token).check();
  Event next() => _read(_api.gen2_v1_poll, stream: true);
}
