PIXEL_FIFO='/tmp/fca-screen-8uk5hisf/pixels.fifo'
ACTION_FIFO='/tmp/fca-screen-8uk5hisf/actions.fifo'
OFFLINE_CAPTURE=false

emu.speedmode("maximum")
local pixels = assert(io.open(PIXEL_FIFO, "wb"))
local actions = assert(io.open(ACTION_FIFO, "rb"))
local names = {"A","B","select","start","up","down","left","right"}
local vals = {1,2,4,8,16,32,64,128}
while true do
  pixels:write(string.format("%08d", emu.framecount()))
  pixels:write(gui.gdscreenshot(true)); pixels:flush()
  local c = actions:read(1)
  if not c then break end
  if not OFFLINE_CAPTURE then
    local bits = string.byte(c)
    local keys = {}
    for i=1,8 do keys[names[i]] = (math.floor(bits / vals[i]) % 2) == 1 end
    joypad.set(1, keys)
  end
  emu.frameadvance()
end
os.exit()
