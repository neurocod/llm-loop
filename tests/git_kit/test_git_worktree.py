"""The worktree pool's command line, permission check, hook choice and shared directories."""

import subprocess
from types import SimpleNamespace

import pytest

from kit_support import git, isolate_git_home, run_kit
from llm_agents.git import worktree

SHARED = worktree.SharedDir("assets/gen/models", what="models", items="local models")
HOSTED = worktree.PoolHost(shared=(SHARED,), share_command="share-models")


@pytest.fixture
def hosted(monkeypatch):
    monkeypatch.setattr(worktree, "HOST", HOSTED)


def _parse(argv):
    return worktree.build_parser().parse_args(argv)


@pytest.mark.parametrize("command", ["land", "next", "release", "drop", "equalize", "share-models"])
def test_a_slot_is_accepted_positionally_and_as_dir(hosted, command):
    """`land --dir wt1` was refused with "unrecognized arguments" while
    `equalize --dir wt1` worked and `equalize wt1` did not (2026-09-13): one
    spelling per command, and never the one the caller reached for."""
    assert worktree.slot_named(_parse([command, "wt1"])) == "wt1"
    assert worktree.slot_named(_parse([command, "--dir", "wt1"])) == "wt1"
    assert worktree.slot_named(_parse([command, "wt1", "--dir", "wt1"])) == "wt1"


def test_equalize_defaults_to_the_current_worktree_and_land_refuses_to_guess():
    assert worktree.slot_named(_parse(["equalize"]), default=".") == "."
    with pytest.raises(worktree.Fail, match="name the slot"):
        worktree.slot_named(_parse(["land"]))


def test_two_different_slots_are_an_error_not_a_pick():
    with pytest.raises(worktree.Fail, match="two different slots"):
        worktree.slot_named(_parse(["land", "wt1", "--dir", "wt2"]))


def test_a_share_command_exists_only_for_a_host_that_shares(hosted, monkeypatch):
    commands = ["status", "new", "equalize", "share-models", "land", "push", "next",
                "release", "drop", "hook-create", "hook-remove"]
    assert list(worktree.build_parser()._subparsers._group_actions[0].choices) == commands
    monkeypatch.setattr(worktree, "HOST", worktree.EMPTY)
    choices = worktree.build_parser()._subparsers._group_actions[0].choices
    assert list(choices) == [c for c in commands if c != "share-models"]


def test_a_host_s_help_texts_replace_the_defaults(monkeypatch):
    def new_help():
        choices = worktree.build_parser()._subparsers._group_actions[0].choices
        return " ".join(choices["new"].format_help().split())

    assert "--no-install skip the host's install step" in new_help()
    monkeypatch.setattr(worktree, "HOST", worktree.PoolHost(help={"--no-install": "skip npm"}))
    assert "--no-install skip npm" in new_help()


def test_the_bare_script_says_it_runs_without_host_rules(tmp_path, monkeypatch):
    isolate_git_home(tmp_path, monkeypatch)
    git(tmp_path, "init", "-q")
    git(tmp_path, "commit", "-q", "--allow-empty", "-m", "Initial")
    done = run_kit("worktree", "status", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert "no host rules given" in done.stderr
    assert "no slot (python -m llm_agents.git.worktree new)" in done.stdout


@pytest.fixture
def settings_tree(tmp_path, monkeypatch):
    main = tmp_path / "main"
    (main / ".claude").mkdir(parents=True)
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    monkeypatch.setattr(worktree, "main_dir", lambda: main)
    monkeypatch.setattr(worktree.Path, "home", classmethod(lambda cls: home))

    def write(where, dirs):
        (where / ".claude" / "settings.json").write_text(
            worktree.json.dumps({"permissions": {"additionalDirectories": [str(d) for d in dirs]}}),
            encoding="utf-8")
    return tmp_path, main, home, write


def test_a_slot_counts_as_permitted_only_when_a_settings_file_lists_it(settings_tree):
    """An unlisted slot parks its agent on a permission prompt (2026-10-09)."""
    root, main, home, write = settings_tree
    wt1, wt4 = root / "main-wt1", root / "main-wt4"
    write(main, [wt1])
    assert worktree.is_permitted(wt1)
    assert not worktree.is_permitted(wt4)
    # A sibling whose name merely starts with a listed one is not inside it.
    assert not worktree.is_permitted(root / "main-wt10")
    write(home, [root])
    assert worktree.is_permitted(wt4)
    assert "additionalDirectories" in worktree.permission_warning("wt4", wt4)


@pytest.mark.parametrize("text", ["{not json", '{"permissions": null}',
                                  '{"permissions": {"additionalDirectories": null}}', "[]"])
def test_unreadable_settings_permit_nothing(settings_tree, text):
    root, main, _, _ = settings_tree
    (main / ".claude" / "settings.json").write_text(text, encoding="utf-8")
    assert not worktree.is_permitted(root / "main-wt1")


def _free_pool(monkeypatch, root, names):
    slots = [worktree.Slot(int(n[2:]), root / f"main-{n}", n, "", False) for n in names]
    monkeypatch.setattr(worktree, "list_slots", lambda: slots)
    monkeypatch.setattr(worktree, "take_next_assignment", lambda: "")
    monkeypatch.setattr(worktree, "slot_state", lambda s: worktree.SlotState(
        exists=True, detached=False, locked=False, lock_reason="", clean=True, unlanded=[], behind=0, head=""))
    monkeypatch.setattr(worktree, "claim", lambda s, reason: True)
    # The pick resets the slot it hands out (`_choose_slot`); these are no repositories.
    monkeypatch.setattr(worktree, "reset_to_main_branch", lambda s, install, strict=True: None)
    return slots


def test_the_hook_never_hands_out_an_unlisted_slot_as_first_free(settings_tree, monkeypatch):
    root, main, _, write = settings_tree
    _free_pool(monkeypatch, root, ["wt1", "wt2"])
    write(main, [root / "main-wt2"])
    slot, _, how = worktree.choose_slot("agent-x", "r")
    assert (slot.name, how) == ("wt2", "first free")
    write(main, [])
    with pytest.raises(worktree.Fail, match="additionalDirectories"):
        worktree.choose_slot("agent-x", "r")
    # Asked for by name, the unlisted slot is handed out (with a warning on stderr).
    slot, _, how = worktree.choose_slot("wt1", "r")
    assert (slot.name, how) == ("wt1", "by name")


# ------------------------------------------------------------ shared dirs

@pytest.fixture
def shared_tree(tmp_path, monkeypatch, hosted):
    main = tmp_path / "main"
    slot = tmp_path / "main-wt2"
    source = main / SHARED.path
    source.mkdir(parents=True)
    slot.mkdir()
    monkeypatch.setattr(worktree, "main_dir", lambda: main)
    return main, slot, source, slot / SHARED.path


def test_shared_files_and_later_additions_are_visible_without_copying(shared_tree):
    _, slot, source, target = shared_tree
    (source / "chair.glb").write_bytes(b"chair")
    ignore = target.parent / ".gitignore"
    ignore.parent.mkdir(parents=True)
    ignore.write_text("*.glb\n", encoding="utf-8")

    worktree.share_dirs(slot)
    assert target.resolve() == source.resolve()
    assert (target / "chair.glb").read_bytes() == b"chair"
    # A file added after setup must need no slot refresh.
    (source / "bed.glb").write_bytes(b"bed")
    assert (target / "bed.glb").read_bytes() == b"bed"
    worktree.share_dirs(slot)
    assert ignore.read_text(encoding="utf-8") == "*.glb\n"
    assert not ignore.is_symlink()


@pytest.mark.skipif(worktree.os.name != "nt", reason="directory junctions are Windows-only")
def test_on_windows_the_link_is_a_junction(shared_tree):
    _, slot, _, target = shared_tree
    worktree.share_dirs(slot)
    assert worktree.is_directory_junction(target) and not target.is_symlink()


@pytest.mark.skipif(worktree.os.name == "nt", reason="Windows links with a junction")
def test_elsewhere_the_link_is_a_symlink(shared_tree):
    _, slot, _, target = shared_tree
    worktree.share_dirs(slot)
    assert target.is_symlink() and not worktree.is_directory_junction(target)


def test_local_files_are_preserved_and_explicit_sharing_refuses(shared_tree):
    _, slot, _, target = shared_tree
    target.mkdir(parents=True)
    model = target / "local.glb"
    model.write_bytes(b"local model")
    worktree.share_dirs(slot, keep_local=True)
    with pytest.raises(worktree.Fail, match="already exists"):
        worktree.share_dirs(slot)
    assert model.read_bytes() == b"local model"


def test_a_local_copy_of_main_files_only_is_replaced_by_the_link(shared_tree):
    # A slot made before its host shared the directory: its copy holds a
    # subset of the main checkout's files, and must not hide the rest.
    _, slot, source, target = shared_tree
    (source / "kit").mkdir()
    (source / "kit" / "chair.glb").write_bytes(b"chair")
    (source / "bed.glb").write_bytes(b"bed")
    (target / "kit").mkdir(parents=True)
    (target / "kit" / "chair.glb").write_bytes(b"chair")
    worktree.share_dirs(slot, keep_local=True)
    assert target.resolve() == source.resolve()
    assert (target / "bed.glb").read_bytes() == b"bed"
    assert (source / "kit" / "chair.glb").read_bytes() == b"chair"


def test_an_empty_local_directory_is_replaced_by_the_link(shared_tree):
    _, slot, source, target = shared_tree
    (source / "bed.glb").write_bytes(b"bed")
    target.mkdir(parents=True)
    worktree.share_dirs(slot, keep_local=True)
    assert (target / "bed.glb").read_bytes() == b"bed"


def test_a_local_file_differing_from_main_keeps_the_copy(shared_tree, capsys):
    _, slot, source, target = shared_tree
    (source / "chair.glb").write_bytes(b"main chair")
    (source / "bed.glb").write_bytes(b"bed")
    target.mkdir(parents=True)
    (target / "bed.glb").write_bytes(b"bed")
    (target / "chair.glb").write_bytes(b"slot chair")   # same size, other bytes
    worktree.share_dirs(slot, keep_local=True)
    assert not worktree.is_link(target)
    assert (target / "chair.glb").read_bytes() == b"slot chair"
    assert "first: chair.glb" in capsys.readouterr().out


@pytest.mark.skipif(worktree.os.name != "nt", reason="directory junctions are Windows-only")
def test_a_link_inside_the_local_copy_keeps_it_and_its_target(shared_tree):
    main, slot, source, target = shared_tree
    outside = main.parent / "outside"
    outside.mkdir()
    (outside / "precious.glb").write_bytes(b"precious")
    target.mkdir(parents=True)
    import _winapi
    _winapi.CreateJunction(str(outside), str(target / "kit"))
    worktree.share_dirs(slot, keep_local=True)
    assert not worktree.is_link(target)
    assert (outside / "precious.glb").read_bytes() == b"precious"


def _after_the_rename(monkeypatch, change):
    """Run `change(aside)` after share_dir's first comparison and rename,
    before it links -- the window a concurrent writer could use."""
    link = worktree._link

    def linking(source, target):
        (aside,) = target.parent.glob(f"{target.name}.pre-share-*")
        change(aside)
        link(source, target)
    monkeypatch.setattr(worktree, "_link", linking)


def _aside(target):
    (aside,) = target.parent.glob(f"{target.name}.pre-share-*")
    return aside


def test_a_copy_of_twins_is_kept_aside_whole_and_named(shared_tree, capsys):
    # Nothing is deleted automatically: every compare-then-delete walk raced
    # a writer (2026-11-26), so the renamed copy stays for a human.
    _, slot, source, target = shared_tree
    (source / "kit").mkdir()
    (source / "kit" / "chair.glb").write_bytes(b"chair")
    (target / "kit").mkdir(parents=True)
    (target / "kit" / "chair.glb").write_bytes(b"chair")
    worktree.share_dirs(slot, keep_local=True)
    assert target.resolve() == source.resolve()
    aside = _aside(target)
    assert (aside / "kit" / "chair.glb").read_bytes() == b"chair"
    out = capsys.readouterr().out
    assert f"moved aside to {aside}: every file there has a byte-identical twin" in out
    assert "can be deleted by hand" in out


def test_a_file_changed_after_the_comparison_is_kept_and_named(
        shared_tree, monkeypatch, capsys):
    _, slot, source, target = shared_tree
    (source / "chair.glb").write_bytes(b"main chair")
    (source / "bed.glb").write_bytes(b"bed")
    target.mkdir(parents=True)
    (target / "chair.glb").write_bytes(b"main chair")
    (target / "bed.glb").write_bytes(b"bed")

    def change(aside):
        (aside / "chair.glb").write_bytes(b"slot chair")
        (aside / "new.glb").write_bytes(b"new")
    _after_the_rename(monkeypatch, change)
    worktree.share_dirs(slot, keep_local=True)
    assert target.resolve() == source.resolve()
    aside = _aside(target)
    assert sorted(p.name for p in aside.iterdir()) == ["bed.glb", "chair.glb", "new.glb"]
    assert (aside / "chair.glb").read_bytes() == b"slot chair"
    assert (source / "chair.glb").read_bytes() == b"main chair"
    out = capsys.readouterr().out
    assert f"moved aside to {aside}: 2 entries there have no byte-identical twin" in out
    assert "first: chair.glb" in out


def test_a_failed_link_renames_the_copy_back(shared_tree, monkeypatch):
    _, slot, source, target = shared_tree
    (source / "chair.glb").write_bytes(b"chair")
    target.mkdir(parents=True)
    (target / "chair.glb").write_bytes(b"chair")

    def failing(source, target):
        raise OSError("link refused")
    monkeypatch.setattr(worktree, "_link", failing)
    with pytest.raises(worktree.Fail, match="renamed back to"):
        worktree.share_dirs(slot, keep_local=True)
    assert (target / "chair.glb").read_bytes() == b"chair"
    assert list(target.parent.glob(f"{target.name}.pre-share-*")) == []


def test_a_failed_link_with_the_name_taken_names_both_paths(shared_tree, monkeypatch):
    _, slot, source, target = shared_tree
    (source / "chair.glb").write_bytes(b"chair")
    target.mkdir(parents=True)
    (target / "chair.glb").write_bytes(b"chair")

    def failing(source, target):
        target.mkdir()      # someone else took the name in the window
        raise OSError("link refused")
    monkeypatch.setattr(worktree, "_link", failing)
    with pytest.raises(worktree.Fail) as caught:
        worktree.share_dirs(slot, keep_local=True)
    aside = _aside(target)
    assert str(aside) in str(caught.value) and str(target) in str(caught.value)
    assert (aside / "chair.glb").read_bytes() == b"chair"


def test_the_main_directory_is_prepared_before_the_rename(shared_tree, monkeypatch):
    # A main checkout directory that cannot be made leaves the copy in place.
    _, slot, source, target = shared_tree
    source.rmdir()
    target.mkdir(parents=True)      # empty: with no main files any file would be own
    mkdir = worktree.Path.mkdir

    def failing(self, *args, **kwargs):
        if self == source:
            raise OSError("mkdir refused")
        return mkdir(self, *args, **kwargs)
    monkeypatch.setattr(worktree.Path, "mkdir", failing)
    with pytest.raises(worktree.Fail, match="left as it was"):
        worktree.share_dirs(slot, keep_local=True)
    assert target.is_dir() and not worktree.is_link(target)
    assert list(target.parent.glob(f"{target.name}.pre-share-*")) == []


@pytest.mark.skipif(worktree.os.name != "nt", reason="directory junctions are Windows-only")
def test_a_junction_into_main_planted_after_the_comparison_is_never_entered(
        shared_tree, monkeypatch):
    # The worst swap: a folder of the copy replaced by a junction to the main
    # checkout's same folder, whose files then compare equal to themselves.
    _, slot, source, target = shared_tree
    (source / "kit").mkdir()
    (source / "kit" / "chair.glb").write_bytes(b"chair")
    (target / "kit").mkdir(parents=True)
    (target / "kit" / "chair.glb").write_bytes(b"chair")
    import _winapi

    def change(aside):
        (aside / "kit" / "chair.glb").unlink()
        (aside / "kit").rmdir()
        _winapi.CreateJunction(str(source / "kit"), str(aside / "kit"))
    _after_the_rename(monkeypatch, change)
    worktree.share_dirs(slot, keep_local=True)
    assert (source / "kit" / "chair.glb").read_bytes() == b"chair"
    aside = _aside(target)
    assert worktree.is_directory_junction(aside / "kit")
    worktree.os.rmdir(aside / "kit")


@pytest.mark.skipif(worktree.os.name != "nt", reason="directory junctions are Windows-only")
def test_comparing_never_enters_a_junction(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.glb").write_bytes(b"precious")
    main = tmp_path / "main"
    (main / "sub" / "late").mkdir(parents=True)
    (main / "sub" / "late" / "precious.glb").write_bytes(b"precious")
    copy = tmp_path / "copy"
    (copy / "sub").mkdir(parents=True)
    import _winapi
    _winapi.CreateJunction(str(outside), str(copy / "sub" / "late"))
    assert worktree.local_only_files(copy, main) == ["sub/late"]
    assert (outside / "precious.glb").read_bytes() == b"precious"
    worktree.os.rmdir(copy / "sub" / "late")


@pytest.mark.skipif(worktree.os.name != "nt", reason="directory junctions are Windows-only")
def test_a_main_directory_linking_back_into_the_slot_is_refused(shared_tree):
    # Every file of the slot's copy would be its own twin, and the only copy
    # would go.
    _, slot, source, target = shared_tree
    (target / "kit").mkdir(parents=True)
    (target / "kit" / "chair.glb").write_bytes(b"only copy")
    source.rmdir()
    import _winapi
    _winapi.CreateJunction(str(target), str(source))
    try:
        with pytest.raises(worktree.Fail, match="overlaps"):
            worktree.share_dirs(slot, keep_local=True)
        assert (target / "kit" / "chair.glb").read_bytes() == b"only copy"
    finally:
        worktree.os.rmdir(source)


@pytest.mark.skipif(worktree.os.name != "nt", reason="directory junctions are Windows-only")
def test_a_main_subfolder_linking_back_into_the_slot_keeps_the_copy(shared_tree):
    _, slot, source, target = shared_tree
    (target / "kit").mkdir(parents=True)
    (target / "kit" / "chair.glb").write_bytes(b"only copy")
    import _winapi
    _winapi.CreateJunction(str(target / "kit"), str(source / "kit"))
    try:
        worktree.share_dirs(slot, keep_local=True)
        assert not worktree.is_link(target)
        assert (target / "kit" / "chair.glb").read_bytes() == b"only copy"
    finally:
        worktree.os.rmdir(source / "kit")


def test_any_reparse_point_in_the_copy_is_its_own(tmp_path, monkeypatch):
    # A cloud placeholder or WSL link is no plain file, whatever its bytes.
    main, copy = tmp_path / "main", tmp_path / "copy"
    main.mkdir()
    copy.mkdir()
    (main / "chair.glb").write_bytes(b"chair")
    (copy / "chair.glb").write_bytes(b"chair")
    lstat = worktree.Path.lstat

    def placeholder(self):
        info = lstat(self)
        if self.name != "chair.glb" or self.parent != copy:
            return info
        return SimpleNamespace(st_mode=info.st_mode, st_reparse_tag=0x9000001A,  # cloud
                               st_file_attributes=worktree.stat.FILE_ATTRIBUTE_REPARSE_POINT)
    monkeypatch.setattr(worktree.Path, "lstat", placeholder)
    assert worktree.local_only_files(copy, main) == ["chair.glb"]


def test_a_link_elsewhere_is_not_replaced(shared_tree, monkeypatch):
    main, slot, _, target = shared_tree
    worktree.share_dirs(slot)
    elsewhere = main.parent / "other-main"
    (elsewhere / SHARED.path).mkdir(parents=True)
    original = target.resolve()
    monkeypatch.setattr(worktree, "main_dir", lambda: elsewhere)
    with pytest.raises(worktree.Fail, match="already links elsewhere"):
        worktree.share_dirs(slot, keep_local=True)
    assert target.resolve() == original


def test_empty_source_is_prepared_before_the_main_checkout_fills_it(shared_tree):
    _, slot, source, target = shared_tree
    source.rmdir()
    worktree.share_dirs(slot)
    assert source.is_dir()
    assert target.resolve() == source.resolve()
    (source / "first.glb").write_bytes(b"first file")
    assert (target / "first.glb").read_bytes() == b"first file"


def test_main_checkout_cannot_be_linked_to_itself(shared_tree):
    main, _, source, _ = shared_tree
    with pytest.raises(worktree.Fail, match="to itself"):
        worktree.share_dirs(main)
    assert source.is_dir()


def test_equalize_links_missing_shared_dirs_without_an_install(shared_tree, monkeypatch):
    _, slot_path, source, target = shared_tree
    source.rmdir()
    installed = []
    monkeypatch.setattr(worktree, "HOST", worktree.PoolHost(
        shared=(SHARED,), install=lambda *a: installed.append(a)))
    monkeypatch.setattr(worktree, "git", lambda *args, **kwargs: SimpleNamespace(stdout="head"))
    monkeypatch.setattr(worktree, "top_git", lambda *args, **kwargs: SimpleNamespace(stdout="head"))
    monkeypatch.setattr(worktree, "all_submodules", lambda: [])
    slot = worktree.Slot(2, slot_path, "wt2", "head", False)
    worktree.reset_to_main_branch(slot, install=False)
    assert target.resolve() == source.resolve()
    assert installed == []


def test_removing_a_worktree_keeps_shared_files(tmp_path, monkeypatch, hosted):
    isolate_git_home(tmp_path, monkeypatch)
    main = tmp_path / "main"
    slot = tmp_path / "main-wt2"
    main.mkdir()
    monkeypatch.setattr(worktree, "main_dir", lambda: main)

    def git(*args):
        subprocess.run(["git", "-C", str(main), *args], check=True, capture_output=True)
    git("init")
    git("-c", "user.name=Shared test", "-c", "user.email=test@example.com",
        "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-m", "Initial")
    git("worktree", "add", "-b", "wt2", str(slot))
    source = main / SHARED.path
    source.mkdir(parents=True)
    model = source / "chair.glb"
    model.write_bytes(b"shared chair")
    worktree.share_dirs(slot)
    # Exercise the real drop command: Git alone follows a Windows junction.
    # Only ever on a slot under this test's own directory.
    assert slot.resolve().is_relative_to(tmp_path.resolve())
    pool_slot = worktree.Slot(2, slot, "wt2", "head", False)
    monkeypatch.setattr(worktree, "find_slot", lambda spec: pool_slot)
    monkeypatch.setattr(worktree, "refuse_unless_idle", lambda slot, **checks: None)
    monkeypatch.setattr(worktree, "all_submodules", lambda: [])
    assert worktree.cmd_drop(_parse(["drop", "wt2"])) == 0
    assert not slot.exists()
    assert model.read_bytes() == b"shared chair"


def _link(link, target):
    """A directory junction on Windows (what a host's share makes there), a symlink elsewhere."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if worktree.os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target.resolve()), str(link.absolute()))
    else:
        link.symlink_to(target.resolve(), target_is_directory=True)


@pytest.fixture
def slot_with_an_unlisted_link(tmp_path, monkeypatch):
    """A real slot holding a link the host never listed (the EMPTY host lists
    none), ignored by git so the slot counts as clean, to a directory OUTSIDE
    the slot."""
    isolate_git_home(tmp_path, monkeypatch)
    main, slot, outside = tmp_path / "main", tmp_path / "main-wt2", tmp_path / "outside"
    main.mkdir()
    (outside / "keep").mkdir(parents=True)
    precious = outside / "keep" / "precious.bin"
    precious.write_bytes(b"not the slot's")
    monkeypatch.setattr(worktree, "HOST", worktree.EMPTY)
    monkeypatch.setattr(worktree, "main_dir", lambda: main)
    git(main, "init", "-q", "-b", worktree.EMPTY.main_branch)
    (main / ".gitignore").write_text("cache/\n", encoding="utf-8")
    git(main, "add", ".gitignore")
    git(main, "commit", "-q", "-m", "Initial")
    git(main, "worktree", "add", "-q", "-b", "wt2", str(slot))
    link = slot / "cache" / "deep" / "outside"
    _link(link, outside)
    assert worktree.is_link(link) and (link / "keep" / "precious.bin").is_file()
    # Only ever on a slot under this test's own directory.
    assert slot.resolve().is_relative_to(tmp_path.resolve())
    pool_slot = worktree.Slot(2, slot, "wt2", "", False)
    monkeypatch.setattr(worktree, "find_slot", lambda spec: pool_slot)
    return slot, link, precious


def test_drop_with_the_empty_host_keeps_what_an_unlisted_link_points_at(slot_with_an_unlisted_link, capsys):
    """Git for Windows follows a junction while removing a worktree, and the
    empty host lists no shared directory: the kit itself must detach it."""
    slot, link, precious = slot_with_an_unlisted_link
    assert worktree.cmd_drop(_parse(["drop", "wt2"])) == 0
    assert not slot.exists()
    assert precious.read_bytes() == b"not the slot's"
    assert f"detached {link}" in capsys.readouterr().out


def test_a_link_that_cannot_be_detached_stops_the_drop_naming_it(slot_with_an_unlisted_link, monkeypatch):
    slot, link, precious = slot_with_an_unlisted_link

    def stuck(path):
        raise PermissionError("in use")

    monkeypatch.setattr(worktree, "_remove_link", stuck)
    with pytest.raises(worktree.Fail, match="cannot detach") as refused:
        worktree.cmd_drop(_parse(["drop", "wt2"]))
    assert str(link) in str(refused.value)
    assert slot.is_dir() and precious.is_file()
