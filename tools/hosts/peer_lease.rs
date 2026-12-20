use super::RESPONSE_LIMIT;
use flock::{Error, RecvHalf, Result, SendHalf, Session};
use std::time::Duration;
use tokio::time::{sleep, timeout};

const PULSE: [u8; 1] = [0];
const PERIOD: Duration = Duration::from_millis(250);
const LEASE: Duration = Duration::from_secs(1);

pub(super) async fn sending<T>(
    tx: &mut SendHalf,
    work: impl Future<Output = Result<T>>,
) -> Result<T> {
    tokio::pin!(work);
    loop {
        tokio::select! {
            biased;
            value = &mut work => return value,
            _ = sleep(PERIOD) => {
                timeout(LEASE, tx.send_bytes(PULSE)).await.map_err(|_| Error::Closed)??;
            }
        }
    }
}

async fn frame(rx: &mut RecvHalf, limit: u32) -> Result<Vec<u8>> {
    timeout(LEASE, rx.recv_bytes_limited(limit))
        .await
        .map_err(|_| Error::Closed)??
        .ok_or(Error::Closed)
}

pub(super) async fn disconnected(rx: &mut RecvHalf, leased: bool) {
    if !leased {
        let _ = rx.recv_bytes_limited(1).await;
        return;
    }
    while let Ok(bytes) = frame(rx, 1).await {
        if bytes != PULSE {
            break;
        }
        tokio::task::yield_now().await;
    }
}

pub(super) async fn response(mut session: Session, leased: bool) -> Result<Option<Vec<u8>>> {
    if !leased {
        return session.recv_bytes_limited(RESPONSE_LIMIT).await;
    }
    let (mut tx, mut rx) = session.split();
    sending(&mut tx, async {
        loop {
            let bytes = frame(&mut rx, RESPONSE_LIMIT).await?;
            if bytes != PULSE {
                return Ok(Some(bytes));
            }
            tokio::task::yield_now().await;
        }
    })
    .await
}
