#pragma once
#include "CoreMinimal.h"
#include "Kismet/BlueprintAsyncActionBase.h"
#include "Gen2Generate.generated.h"

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FGen2Reply, FString, Message);

UCLASS()
class GEN2RUNTIME_API UGen2Generate : public UBlueprintAsyncActionBase {
    GENERATED_BODY()
public:
    UPROPERTY(BlueprintAssignable)
    FGen2Reply Completed;

    UPROPERTY(BlueprintAssignable)
    FGen2Reply Failed;

    UFUNCTION(BlueprintCallable, Category="Gen2",
              meta=(BlueprintInternalUseOnly="true", WorldContext="WorldContextObject"))
    static UGen2Generate* Generate(UObject* WorldContextObject, FString ModelPath, FString Prompt);

    virtual void Activate() override;

private:
    FString Model;
    FString Text;
};
