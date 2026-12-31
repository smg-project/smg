use openmetrics_parser::{MetricFamily, MetricsExposition, PrometheusType, PrometheusValue};
use tracing::warn;

#[derive(Debug)]
pub struct MetricPack {
    pub labels: Vec<(String, String)>,
    pub metrics_text: String,
}

type PrometheusExposition = MetricsExposition<PrometheusType, PrometheusValue>;
type PrometheusFamily = MetricFamily<PrometheusType, PrometheusValue>;

const MAX_PARSE_ERROR_BYTES: usize = 512;

fn format_parse_error(err: &openmetrics_parser::ParseError, colon_escape: &str) -> String {
    let raw = format!("{err:?}").replace(colon_escape, ":");
    if raw.len() <= MAX_PARSE_ERROR_BYTES {
        return raw;
    }
    let end = raw.floor_char_boundary(MAX_PARSE_ERROR_BYTES);
    format!("{}...(truncated, {} bytes total)", &raw[..end], raw.len())
}

/// `openmetrics_parser` rejects colons in metric names, which engines use as a prefix, so colons
/// are escaped before parsing and restored in the output.
pub fn aggregate_metrics(metric_packs: Vec<MetricPack>) -> anyhow::Result<String> {
    let colon_escape = unused_colon_escape(&metric_packs);
    let mut expositions = vec![];
    for metric_pack in metric_packs {
        let metrics_text = metric_pack.metrics_text.replace(':', &colon_escape);

        let exposition = match openmetrics_parser::prometheus::parse_prometheus(&metrics_text) {
            Ok(x) => x,
            Err(err) => {
                let error = format_parse_error(&err, &colon_escape);
                warn!(
                    labels = ?metric_pack.labels,
                    bytes = metric_pack.metrics_text.len(),
                    error = %error,
                    "aggregate_metrics error when parsing text"
                );
                continue;
            }
        };
        let exposition = transform_metrics(exposition, &metric_pack.labels);
        expositions.push(exposition);
    }

    let text = try_reduce(expositions, merge_exposition)?
        .map(|x| format!("{x}").replace(&colon_escape, ":"))
        .unwrap_or_default();
    Ok(text)
}

/// Picks an escape absent from the input so restoring colons cannot rewrite a literal one; only the
/// first character is `x`, so adjacent escapes cannot combine.
fn unused_colon_escape(metric_packs: &[MetricPack]) -> String {
    let mut n = 0u64;
    loop {
        let escape = format!("xsmgcolon{n}z");
        let used = metric_packs.iter().any(|pack| {
            pack.metrics_text.contains(&escape)
                || pack
                    .labels
                    .iter()
                    .any(|(key, value)| key.contains(&escape) || value.contains(&escape))
        });
        if !used {
            return escape;
        }
        n += 1;
    }
}

fn transform_metrics(
    mut exposition: PrometheusExposition,
    extra_labels: &[(String, String)],
) -> PrometheusExposition {
    for family in exposition.families.values_mut() {
        *family = family.with_labels(extra_labels.iter().map(|(k, v)| (k.as_str(), v.as_str())));
    }
    exposition
}

fn merge_exposition(
    a: PrometheusExposition,
    b: PrometheusExposition,
) -> anyhow::Result<PrometheusExposition> {
    let mut ans = a;
    for (name, family_b) in b.families {
        let family_merged = if let Some(family_a) = ans.families.remove(&name) {
            merge_family(family_a, family_b)?
        } else {
            family_b
        };
        ans.families.insert(name, family_merged);
    }
    Ok(ans)
}

fn merge_family(a: PrometheusFamily, b: PrometheusFamily) -> anyhow::Result<PrometheusFamily> {
    let (a, b) = align_labels(a, b);
    a.with_samples(b.into_iter_samples())
        .map_err(|e| anyhow::anyhow!("failed to merge samples: {e:?}"))
}

fn align_labels(a: PrometheusFamily, b: PrometheusFamily) -> (PrometheusFamily, PrometheusFamily) {
    let a_names = a.get_label_names();
    let b_names = b.get_label_names();
    if a_names == b_names {
        return (a, b);
    }

    let pad = |family: PrometheusFamily, other_names: &[String]| -> PrometheusFamily {
        let own_names = family.get_label_names();
        let missing: Vec<(&str, &str)> = other_names
            .iter()
            .filter(|n| !own_names.contains(n))
            .map(|n| (n.as_str(), ""))
            .collect();
        if missing.is_empty() {
            family
        } else {
            family.with_labels(missing)
        }
    };

    let a_names = a_names.to_vec();
    let b_names = b_names.to_vec();
    (pad(a, &b_names), pad(b, &a_names))
}

fn try_reduce<I, T, E, F>(iterable: I, f: F) -> Result<Option<T>, E>
where
    I: IntoIterator<Item = T>,
    F: FnMut(T, T) -> Result<T, E>,
{
    let mut it = iterable.into_iter();
    let first = match it.next() {
        None => return Ok(None),
        Some(x) => x,
    };

    Ok(Some(it.try_fold(first, f)?))
}

#[cfg(test)]
mod tests;
