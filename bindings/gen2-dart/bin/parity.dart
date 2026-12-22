import 'dart:ffi';
import 'package:gen2/gen2.dart';

void main(List<String> args) {
  final model = Session.open(DynamicLibrary.open(args[0]), args[1],
      budgetMB: 4096, context: 2048);
  try {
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
      chat.start(args[2], 8, greedy: true);
      if (chat.invocation() == 0) throw StateError('missing invocation');
      while (true) {
        final event = chat.next();
        print(event.json);
        if (event.done) break;
      }
      print(chat.report());
      print(chat.explainAnalyze());
    } finally {
      chat.close();
    }
  } finally {
    model.close();
  }
}
