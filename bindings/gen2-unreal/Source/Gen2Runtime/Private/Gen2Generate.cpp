#include "Gen2Generate.h"
#include "Async/Async.h"
#include "Dom/JsonObject.h"
#include "Modules/ModuleManager.h"
#include "Serialization/JsonSerializer.h"
#include "gen2.hpp"

IMPLEMENT_MODULE(FDefaultModuleImpl, Gen2Runtime)

UGen2Generate* UGen2Generate::Generate(UObject* WorldContextObject, FString ModelPath, FString Prompt) {
    auto* Action = NewObject<UGen2Generate>();
    Action->RegisterWithGameInstance(WorldContextObject);
    Action->Model = MoveTemp(ModelPath);
    Action->Text = MoveTemp(Prompt);
    return Action;
}

void UGen2Generate::Activate() {
    Async(EAsyncExecution::ThreadPool, [Weak = TWeakObjectPtr<UGen2Generate>(this), Path = Model, Input = Text]() {
        FString Reply;
        bool Success = false;
        try {
            auto Chat = gen2::session::open(TCHAR_TO_UTF8(*Path), 4096, 2048);
            Chat.load();
            Chat.start_greedy(TCHAR_TO_UTF8(*Input), 128);
            for (;;) {
                auto Event = Chat.next();
                if (Event.done) break;
                TSharedPtr<FJsonObject> Data;
                FString Piece;
                const FString Json = UTF8_TO_TCHAR(Event.json.c_str());
                if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json), Data)
                    || !Data.IsValid() || !Data->TryGetStringField(TEXT("text"), Piece)) {
                    throw std::runtime_error("Invalid Gen2 event");
                }
                Reply += Piece;
            }
            Success = true;
        } catch (const std::exception& Error) {
            Reply = UTF8_TO_TCHAR(Error.what());
        }
        AsyncTask(ENamedThreads::GameThread, [Weak, Reply = MoveTemp(Reply), Success]() {
            if (auto* Action = Weak.Get()) {
                if (Success) Action->Completed.Broadcast(Reply);
                else Action->Failed.Broadcast(Reply);
                Action->SetReadyToDestroy();
            }
        });
    });
}
