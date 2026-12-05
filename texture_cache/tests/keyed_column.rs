//! Child state follows its key when a reporting keyed column is rebuilt.

use iced_core::widget::Tree;
use iced_texture_cache::{Element, Renderer, keyed, layer};
use iced_widget::{Space, text_input};

type InputState = text_input::State<<Renderer as iced_core::text::Renderer>::Paragraph>;

fn inputs(keys: &[u8]) -> Element<'static, ()> {
    keyed::column(keys.iter().map(|&key| (key, text_input("", "").into()))).into()
}

fn focused(tree: &Tree) -> Vec<bool> {
    tree.children
        .iter()
        .map(|child| child.state.downcast_ref::<InputState>().is_focused())
        .collect()
}

#[test]
fn focus_follows_key_through_moves_insertions_and_removals() {
    let mut tree = Tree::new(inputs(&[1, 2, 3]));
    tree.children[0].state.downcast_mut::<InputState>().focus();

    tree.diff(inputs(&[3, 2, 1]));
    assert_eq!(focused(&tree), [false, false, true]);

    tree.diff(inputs(&[4, 1, 5, 2]));
    assert_eq!(focused(&tree), [false, true, false, false]);

    tree.diff(inputs(&[4, 5, 2]));
    tree.diff(inputs(&[1, 4, 5, 2]));
    assert_eq!(focused(&tree), [false; 4]);
}

#[test]
fn same_key_can_change_widget_type() {
    let before: Element<'_, ()> = keyed::column([(1, Space::new().into())]).into();
    let after: Element<'_, ()> = keyed::column([(1, layer(Space::new()).into())]).into();
    let mut tree = Tree::new(&before);

    tree.diff(&after);
    assert_eq!(tree.children[0].tag, Tree::new(&after).children[0].tag);
    tree.diff(&before);
    assert_eq!(tree.children[0].tag, Tree::new(&before).children[0].tag);

    let moved: Element<'_, ()> =
        keyed::column([(2, Space::new().into()), (1, layer(Space::new()).into())]).into();
    tree.diff(&moved);
    assert_eq!(tree.children[1].tag, Tree::new(&after).children[0].tag);
}

#[test]
#[should_panic(expected = "each child must have a key")]
fn from_vecs_requires_a_key_for_each_child() {
    let _ = keyed::Column::<u8, ()>::from_vecs(vec![], vec![Space::new().into()]);
}

#[test]
fn duplicate_keys_match_previous_occurrences_in_order() {
    let mut tree = Tree::new(inputs(&[1, 2, 1, 1]));
    tree.children[2].state.downcast_mut::<InputState>().focus();

    tree.diff(inputs(&[1, 1, 2, 1, 1]));
    assert_eq!(focused(&tree), [false, true, false, false, false]);

    tree.diff(inputs(&[2, 1]));
    tree.diff(inputs(&[1, 1]));
    assert_eq!(focused(&tree), [false, false]);
}

#[test]
fn reversing_many_children_uses_linear_key_comparisons() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COMPARISONS: AtomicUsize = AtomicUsize::new(0);

    #[derive(Copy, Clone, Eq)]
    struct Key(usize);

    impl PartialEq for Key {
        fn eq(&self, other: &Self) -> bool {
            COMPARISONS.fetch_add(1, Ordering::Relaxed);
            self.0 == other.0
        }
    }

    impl std::hash::Hash for Key {
        fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
            self.0.hash(state);
        }
    }

    const COUNT: usize = 10_000;
    let space = |k| (Key(k), Space::new().into());
    let before: Element<'_, ()> = keyed::column((0..COUNT).map(space)).into();
    let after: Element<'_, ()> = keyed::column((0..COUNT).rev().map(space)).into();
    let mut tree = Tree::new(&before);
    tree.diff(&after);
    let comparisons = COMPARISONS.load(Ordering::Relaxed);
    assert!(comparisons < COUNT * 10, "{comparisons} key comparisons");
}
