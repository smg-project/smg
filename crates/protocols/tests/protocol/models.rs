use openai_protocol::{model_card::ModelCard, models::ModelObject};

struct Holder {
    entry: ModelObject,
}

fn a_card() -> ModelCard {
    ModelCard::new("a-model")
}

fn id_len(entry: ModelObject) -> usize {
    entry.id.len()
}

fn the_answer_of_a_function(card: ModelCard) -> ModelObject {
    card.into_model_object()
}

fn called_by_path(card: ModelCard) -> ModelObject {
    ModelCard::into_model_object(card)
}

fn pushed(list: &mut Vec<ModelObject>, card: ModelCard) {
    list.push(card.into_model_object());
}

#[test]
fn every_call_shape_of_into_model_object_compiles_from_outside() {
    let named: ModelObject = a_card().into_model_object();
    assert_eq!(named.id, "a-model");
    assert_eq!(the_answer_of_a_function(a_card()).object, "model");
    let by_path: Vec<ModelObject> = [a_card()]
        .into_iter()
        .map(ModelCard::into_model_object)
        .collect();
    let by_closure: Vec<ModelObject> = [a_card()]
        .into_iter()
        .map(|card| card.into_model_object())
        .collect();
    assert_eq!((by_path.len(), by_closure.len()), (1, 1));
    assert_eq!(id_len(a_card().into_model_object()), "a-model".len());
    let mut list = Vec::new();
    pushed(&mut list, a_card());
    assert_eq!(list.len(), 1);
    let handed = a_card().into_model_object();
    assert_eq!(id_len(handed), "a-model".len());
    let holder = Holder {
        entry: a_card().into_model_object(),
    };
    assert_eq!(holder.entry.created, 0);
    assert_eq!(called_by_path(a_card()).owned_by, "self_hosted");
    assert_eq!(a_card().into_model_object().id, "a-model");
    let entry = a_card().into_model_object();
    assert_eq!(entry.owned_by, "self_hosted");
    let value = serde_json::to_value(a_card().into_model_object()).unwrap();
    assert_eq!(value["id"], "a-model");
    let text = serde_json::to_string(&a_card().into_model_object()).unwrap();
    assert!(text.contains("\"object\":\"model\""), "{text}");
    assert!(format!("{:?}", a_card().into_model_object()).contains("a-model"));
    let read = Some(a_card().into_model_object()).map(|entry| entry.id);
    assert_eq!(read.as_deref(), Some("a-model"));
    assert_eq!(a_card().into_model_object().clone().id, "a-model");
}
