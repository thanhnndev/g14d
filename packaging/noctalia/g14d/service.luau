-- One `g14d-shell watch` for the whole plugin: it prints a state block (key=value lines, then `end`)
-- at start and on every D-Bus change. The raw block goes into shared state; entries parse it.
local shell = noctalia.getConfig("shell_path") or "g14d-shell"
local lines = {}

noctalia.runStream(shell .. " watch", function(line)
	if line == "end" then
		noctalia.state.set("block", table.concat(lines, "\n"))
		lines = {}
	else
		table.insert(lines, line)
	end
end)
