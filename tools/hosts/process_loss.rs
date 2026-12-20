use super::*;
use pio_flock::{peer_cancel_count, peer_partial_count, peer_settled_count};
use pio_protocol::generation::Finish;
use std::io::{self, Write};

fn send(event: &str, value: &str) -> Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &(event, value))?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn receive(expected: &str) -> Result<String> {
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    let (event, value): (String, String) = serde_json::from_str(&line)?;
    if event != expected {
        return Err("unexpected supervisor command".into());
    }
    Ok(value)
}

async fn pair(
    controller: &SharingController,
    generation: Decimal,
    compute: bool,
) -> Result<String> {
    let node = controller
        .request(generation, Cmd::Start {})
        .await?
        .node_id
        .ok_or("node identity missing")?;
    send("node", &node)?;
    let view = if compute {
        let invitation = controller
            .request(generation, Cmd::Invite {})
            .await?
            .invitation
            .ok_or("missing invitation")?;
        send("invitation", &loopback(invitation.uri)?)?;
        until(controller, generation, |v| v.comparison.is_some()).await?
    } else {
        let invitation = receive("invitation")?;
        controller
            .request(generation, Cmd::Join { invitation })
            .await?
    };
    let comparison = view.comparison.ok_or("missing comparison")?;
    send("words", &comparison.words)?;
    let peer = receive("confirm")?;
    if peer != comparison.peer {
        return Err("unexpected peer".into());
    }
    controller
        .request(
            generation,
            Cmd::Confirm {
                attempt_id: comparison.id,
            },
        )
        .await?;
    until(controller, generation, |v| {
        v.devices.len() == 1 && v.devices[0].id == peer
    })
    .await?;
    send("paired", "ok")?;
    Ok(peer)
}

async fn service(h: &HostHandle, g: Decimal, peer: &str, path: PathBuf) -> Result<()> {
    receive("grant")?;
    h.select_model_in_session(path, g)?
        .recv_timeout(Duration::from_secs(10))??;
    grant(h, peer, PeerService::ChatInference, 0, true)?;
    send("granted", "ok")?;
    if receive("arm")? == "expect_decline" {
        assert_eq!(pio_flock::peer_start_count(), 0);
        assert_eq!(peer_partial_count(), 0);
        assert_eq!(peer_cancel_count(), 0);
        assert_eq!(peer_settled_count(), 0);
        return send("idle", "ok");
    }
    let before = peer_partial_count();
    assert!(before <= 1 && peer_cancel_count() == 0 && peer_settled_count() == 1);
    send("armed", "ok")?;
    advanced(peer_partial_count, before).await?;
    assert_eq!(peer_settled_count(), 1);
    send("partial", "ok")?;
    receive("observe")?;
    tokio::time::timeout(Duration::from_secs(60), async {
        while peer_settled_count() == 1 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await?;
    assert_eq!(peer_settled_count(), 2);
    assert_eq!(peer_partial_count(), before + 1);
    let result = if peer_cancel_count() == 1 {
        "native_cancelled"
    } else {
        "settled_without_cancellation"
    };
    send("terminal", result)
}

async fn origin(h: &HostHandle, g: Decimal, peer: &str) -> Result<()> {
    call(
        h,
        HostCommand::SelectInferenceTarget {
            request: Selection {
                command_id: id(),
                expected_revision: Decimal(0),
                task: Task::Chat,
                target: Target::Paired {
                    peer: peer.into(),
                    revoked: false,
                },
            },
        },
    )?;
    assert!(h.inference_target_in_session(Task::Chat, g)?.peer()? == Some(peer));
    let router = h.inference_router();
    let started = Instant::now();
    loop {
        match router.model(peer) {
            Err(e) if e.code == ErrorCode::Denied => break,
            Err(e) if e.code == ErrorCode::Busy && started.elapsed() < Duration::from_secs(20) => {
                tokio::time::sleep(Duration::from_millis(100)).await
            }
            _ => return Err("ungranted model lookup was not denied".into()),
        }
    }
    send("denied", "ok")?;
    let expect_decline = receive("lookup")? == "expect_decline";
    let started = Instant::now();
    let model = loop {
        match router.model(peer) {
            Ok(model) => break model,
            Err(e)
                if matches!(e.code, ErrorCode::Denied | ErrorCode::Busy)
                    && started.elapsed() < Duration::from_secs(120) =>
            {
                tokio::time::sleep(Duration::from_millis(250)).await
            }
            Err(e) => return Err(e.into()),
        }
    };
    assert!(model.provenance.sha256 == std::env::var("PIO_MODEL_SHA256")?);
    assert!(model.provenance.engine_revision == pio_gen2::ENGINE_REVISION);
    let message = |text| {
        ContextItem::Message(ContextMessage {
            role: Role::User,
            text,
            images: vec![],
        })
    };
    let nonce = format!("PIO{}", &id().simple().to_string()[..5]);
    let mut request = Request {
        attempt_id: id(),
        step_id: id(),
        model: model.provenance,
        items: vec![message(format!(
            "Reply with exactly this identifier and nothing else: {nonce}"
        ))],
        catalog: None,
        tool_choice: ToolChoice::None,
        tool_template: model.tool_template,
        system: "You are a concise assistant.".into(),
        max_tokens: 128,
        max_output_bytes: 8192,
    };
    let control = completed(&mut router.generate(peer, request.clone())?).await;
    if expect_decline {
        let denial = control.unwrap_err();
        assert_eq!(denial.code, ErrorCode::Denied);
        assert_eq!(denial.message, "Peer generation requires heartbeat support");
        return send("declined", "ok");
    }
    let control = control?;
    assert!(
        control.attempt_id == request.attempt_id
            && control.step_id == request.step_id
            && control.finish == Finish::Stop
            && control.calls.is_empty()
            && control.text.contains(&nonce)
    );
    send("bound", "ok")?;
    receive("generate")?;
    request.attempt_id = id();
    request.step_id = id();
    request.system = "Answer in detail.".into();
    request.items = vec![message(
        "Write a long numbered list of all the cities in the world.".into(),
    )];
    request.max_tokens = 4096;
    request.max_output_bytes = 65536;
    let expected = (request.attempt_id, request.step_id);
    let mut job = router.generate(peer, request)?;
    receive("pending")?;
    assert!(job.poll().is_none());
    let started = Instant::now();
    send("pending", "ok")?;
    if receive("observe")? == "finish" {
        let output = completed(&mut job).await?;
        assert!(started.elapsed() > Duration::from_secs(1));
        assert_eq!((output.attempt_id, output.step_id), expected);
        assert!(matches!(output.finish, Finish::Stop | Finish::Length));
        assert!(output.calls.is_empty() && !output.text.is_empty());
        return send("delivered", "ok");
    }
    assert_eq!(
        completed(&mut job).await.unwrap_err().code,
        ErrorCode::Interrupted
    );
    send("interrupted", "ok")
}

pub(super) async fn run(role: &str, model: PathBuf) -> Result<()> {
    let compute = match role {
        "compute" => true,
        "origin" => false,
        _ => return Err("invalid process role".into()),
    };
    send("role", role)?;
    send("engine", pio_gen2::ENGINE_REVISION)?;
    send("flock", pio_flock::FLOCK_REVISION)?;
    let root = tempfile::tempdir()?;
    let path = root.path().join(role);
    Host::create_encrypted_test_fixture(&path)?;
    let host = Host::start_encrypted(path)?;
    let h = host.handle();
    call(
        &h,
        HostCommand::UnlockProfile {
            expected_generation: h.profile_status().generation,
        },
    )?;
    let g = h.profile_status().generation;
    let c = SharingController::new(h.clone());
    let peer = pair(&c, g, compute).await?;
    if compute {
        service(&h, g, &peer, model).await?;
    } else {
        origin(&h, g, &peer).await?;
    }
    c.request(g, Cmd::Stop {}).await?;
    until(&c, g, |v| v.phase == SharingPhase::Off).await?;
    drop(c);
    drop(h);
    tokio::task::spawn_blocking(move || host.close()).await??;
    send("shutdown", "ok")
}
