import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';
import 'package:gen2/gen2.dart';

void main(List<String> args) {
  final media = args.length == 5;
  final model = Session.open(DynamicLibrary.open(args[0]), args[1],
      budgetMB: media ? 6144 : 4096,
      context: 2048,
      projector: media ? args[3] : null);
  try {
    model.update(memory: 1, thermal: 1);
    try {
      model.newSession();
      throw StateError('expected idle');
    } on Gen2Exception catch (e) {
      if (e.code != 5) rethrow;
    }
    print(model.explain());
    model.load();
    print(model.loadReport());
    final chat = model.newSession();
    try {
      model.close();
      if (media && args[2] == '--audio') {
        final data = ByteData.sublistView(File(args[4]).readAsBytesSync());
        if (data.lengthInBytes % 4 != 0)
          throw FormatException('Invalid PCM size');
        final pcm = List<double>.generate(data.lengthInBytes ~/ 4,
            (i) => data.getFloat32(i * 4, Endian.little));
        chat.startMedia(32, mode: MediaMode.transcribe, pcm: pcm);
        drain(chat);
        final speech = chat.newSession();
        try {
          speech.startMedia(128,
              mode: MediaMode.speak, prompt: 'Good morning.');
          drain(speech);
        } finally {
          speech.close();
        }
        return;
      }
      if (media) {
        chat.startMedia(8, prompt: args[2], image: args[4]);
      } else {
        chat.prepareOpening();
        chat.withdraw();
        chat.start(args[2], 8, greedy: true);
      }
      drain(chat);
    } finally {
      chat.close();
    }
  } finally {
    model.close();
  }
}

void drain(Session chat) {
  if (chat.invocation() == 0) throw StateError('missing invocation');
  while (true) {
    final event = chat.next();
    print(event.json);
    if (event.done) break;
  }
  print(chat.report());
  print(chat.explainAnalyze());
}
