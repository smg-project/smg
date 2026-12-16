//! A worker that speaks the made-up protocol of `client.rs`. It serves no
//! model: it answers the protocol's three words from what it is told, and
//! keeps the words it was asked.

use std::{
    io,
    net::{Ipv4Addr, SocketAddr},
    sync::{
        atomic::{AtomicBool, Ordering::Relaxed},
        Arc, Mutex, PoisonError,
    },
};

use tokio::{
    io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader},
    net::{TcpListener, TcpStream},
    task::JoinSet,
};

/// What the worker answers, and the words it was asked.
#[derive(Debug)]
pub struct Told {
    /// The model the worker says it serves.
    pub model: &'static str,
    /// Whether the worker says it can serve. Its owner may turn it while
    /// the worker serves.
    pub healthy: AtomicBool,
    /// Its requests running and waiting.
    load: (u32, u32),
    /// Every word a caller asked, in order.
    asked: Mutex<Vec<String>>,
}

impl Told {
    /// A worker of `model` that can serve, with `running` requests running
    /// and `waiting` waiting.
    pub fn of(model: &'static str, running: u32, waiting: u32) -> Arc<Self> {
        Arc::new(Self {
            model,
            healthy: AtomicBool::new(true),
            load: (running, waiting),
            asked: Mutex::default(),
        })
    }

    /// How often the worker was asked `word`.
    pub fn asked(&self, word: &str) -> usize {
        let asked = self.asked.lock().unwrap_or_else(PoisonError::into_inner);
        asked.iter().filter(|line| line.as_str() == word).count()
    }

    /// How many lines the worker was asked that are no word of the
    /// protocol: a call of another protocol would be one.
    pub fn asked_no_word(&self) -> usize {
        let asked = self.asked.lock().unwrap_or_else(PoisonError::into_inner);
        let words = ["health", "model", "load"];
        let other = |line: &&String| !words.contains(&line.as_str());
        asked.iter().filter(other).count()
    }

    /// The worker's line for `word`, which it keeps as asked.
    fn line_for(&self, word: &str) -> String {
        let mut asked = self.asked.lock().unwrap_or_else(PoisonError::into_inner);
        asked.push(word.to_owned());
        let (running, waiting) = self.load;
        match word {
            "health" if self.healthy.load(Relaxed) => "ok\n".to_owned(),
            "health" => "still loading\n".to_owned(),
            "model" => format!("{}\n", self.model),
            "load" => format!("{running} {waiting}\n"),
            _ => "not a word of the protocol\n".to_owned(),
        }
    }
}

/// Serves `told` on a loopback port of the system's choice, one caller at
/// a time, until the returned task drops. Returns the worker's address
/// beside it.
pub async fn serve(told: Arc<Told>) -> io::Result<(SocketAddr, JoinSet<()>)> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
    let address = listener.local_addr()?;
    let mut served = JoinSet::new();
    served.spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            // A caller that left mid-call is that caller's loss alone.
            let _ = answer(stream, &told).await;
        }
    });
    Ok((address, served))
}

/// One call: the caller's word read, and the worker's line written. A
/// caller that dials and asks nothing is answered nothing.
async fn answer(stream: TcpStream, told: &Told) -> io::Result<()> {
    let mut stream = BufReader::new(stream);
    let mut word = String::new();
    if stream.read_line(&mut word).await? == 0 {
        return Ok(());
    }
    let line = told.line_for(word.trim_end());
    stream.get_mut().write_all(line.as_bytes()).await
}
