local IsaacRL = RegisterMod("isaac_rl_bridge", 1)
local socket = require("socket")

local FRAME_REPEAT = math.max(1, math.min(12, math.floor(tonumber(os.getenv("ISAAC_RL_FRAME_REPEAT")) or 4)))
local HOST = os.getenv("ISAAC_RL_HOST") or "127.0.0.1"
local port = tonumber(os.getenv("ISAAC_RL_PORT"))
local arena = os.getenv("ISAAC_RL_BOSS") == "1"
if not port then
    local file = io.open("mods/isaac_rl_bridge/port.txt", "r")
    if file then
        port = tonumber(file:read("*a"))
        file:close()
    end
end
port = port or 5555

local tcp, tick, run, floor = nil, 0, 0, 0
local next_packet, next_connect, next_render_connect, next_reset = 0, 0, 0, 0
local reset_command, arena_room, last_packet
local prepare_arena, outcome = false, 0
local action = {0, 0, 0, 0}
local DIRECTIONS = {
    Vector(1, 0), Vector(0.707, 0.707), Vector(0, 1), Vector(-0.707, 0.707),
    Vector(-1, 0), Vector(-0.707, -0.707), Vector(0, -1), Vector(0.707, -0.707)
}

-- Events accumulate across all frames of one action. Clear awards and inventory
-- changes are independent of the filtered entity slots used by the policy.
local events, cleared, pending_damage = {}, {}, {}
local last_items, last_keys, last_active
local function clear_events()
    -- Enemy HP lost, contact, projectile, fire, spikes, other half-hearts,
    -- room clears, boss clears, collectibles, treasure collectibles, keys.
    events = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
end
clear_events()

local function bit(value)
    return value and 1 or 0
end

local function health(player)
    return player:GetHearts() + player:GetSoulHearts() + player:GetEternalHearts() + player:GetBoneHearts()
end

local function is_hostile(entity)
    return entity:IsActiveEnemy(false) and not entity:HasEntityFlags(EntityFlag.FLAG_FRIENDLY)
end

local function damage_bucket(flags, source)
    if (flags & DamageFlag.DAMAGE_FIRE) ~= 0 or (source and source.Type == EntityType.ENTITY_FIREPLACE) then
        return 4
    elseif (flags & (DamageFlag.DAMAGE_SPIKES | DamageFlag.DAMAGE_CURSED_DOOR | DamageFlag.DAMAGE_POOP)) ~= 0 then
        return 5
    elseif source and source.Type == EntityType.ENTITY_PROJECTILE then
        return 3
    elseif source and is_hostile(source) and
        (flags & (DamageFlag.DAMAGE_EXPLOSION | DamageFlag.DAMAGE_LASER | DamageFlag.DAMAGE_TNT)) == 0 then
        return 2
    end
    return 6
end

local function from_player(source)
    -- Tears, lasers, familiar attacks and explosions can have indirect owners.
    for _ = 1, 5 do
        if not source then break end
        local familiar = source:ToFamiliar()
        if source.Type == EntityType.ENTITY_PLAYER or (familiar and familiar.Player) then return true end
        source = source.SpawnerEntity or source.Parent
    end
    return false
end

local function settle_hit(hit, remaining)
    local lost = math.max(0, hit.before - remaining)
    events[hit.bucket] = events[hit.bucket] + math.min(lost, hit.amount)
end

function IsaacRL:on_damage(entity, amount, flags, source)
    if not tcp or reset_command or outcome ~= 0 then return end
    local player = entity:ToPlayer()
    if not player and not is_hostile(entity) then return end
    local key = GetPtrHash(entity)
    local before = player and health(player) or math.max(0, entity.HitPoints)
    local hit = pending_damage[key]
    if hit then
        settle_hit(hit, before)
        pending_damage[key] = nil
    end
    local attacker = source and source.Entity
    if player or from_player(attacker) then
        -- MC_ENTITY_TAKE_DMG runs before damage. Settle against actual HP at
        -- the next hit or update so canceled hits and phase changes earn nothing.
        pending_damage[key] = {
            entity = entity, player = player, before = before, amount = amount,
            bucket = player and damage_bucket(flags, attacker) or 1
        }
    end
end

function IsaacRL:on_entity_kill(entity)
    local key = GetPtrHash(entity)
    local hit = pending_damage[key]
    if hit and not hit.player then
        settle_hit(hit, 0)
        pending_damage[key] = nil
    end
end

local function collect_events(player, room)
    for key, hit in pairs(pending_damage) do
        if hit.entity:Exists() then
            settle_hit(hit, hit.player and health(hit.player) or math.max(0, hit.entity.HitPoints))
        end
        pending_damage[key] = nil
    end

    local items, keys, active = player:GetCollectibleCount(), player:GetNumKeys(), player:GetActiveItem()
    if last_items then
        local gained = math.max(0, items - last_items)
        if gained == 0 and items == last_items and active ~= 0 and active ~= last_active then
            gained = 1 -- An active item can replace another without increasing inventory size.
        end
        events[9] = events[9] + gained
        if room:GetType() == RoomType.ROOM_TREASURE then events[10] = events[10] + gained end
        events[11] = events[11] + math.max(0, keys - last_keys)
    end
    last_items, last_keys, last_active = items, keys, active
end

local function add_position(rows, position, radius, kind)
    rows[#rows + 1] = string.format("%.1f,%.1f,%.1f,%d", position.X, position.Y, radius, kind)
end

local function can_collect_heart(player, kind)
    if kind == HeartSubType.HEART_SOUL or kind == HeartSubType.HEART_HALF_SOUL then
        return player:CanPickSoulHearts()
    elseif kind == HeartSubType.HEART_BLACK then
        return player:CanPickBlackHearts()
    elseif kind == HeartSubType.HEART_BONE then
        return player:CanPickBoneHearts()
    elseif kind == HeartSubType.HEART_BLENDED then
        return player:CanPickRedHearts() or player:CanPickSoulHearts()
    elseif kind == HeartSubType.HEART_ETERNAL then
        return true
    elseif kind == HeartSubType.HEART_GOLDEN then
        return false
    end
    return player:CanPickRedHearts()
end

local function serialize()
    local game = Game()
    local level, room, player = game:GetLevel(), game:GetRoom(), Isaac.GetPlayer(0)
    local pos, vel = player.Position, player.Velocity
    local room_type = room:GetType()
    local room_idx = level:GetCurrentRoomDesc().SafeGridIndex
    local tl, br = room:GetTopLeftPos(), room:GetBottomRightPos()
    local sensors, enemies, projectiles, doors, pickups, objects = {}, {}, {}, {}, {}, {}

    for _, dir in ipairs(DIRECTIONS) do
        for _, distance in ipairs({40, 80}) do
            local collision = room:GetGridCollisionAtPos(pos + dir * distance)
            sensors[#sensors + 1] = bit(collision ~= GridCollisionClass.COLLISION_NONE)
        end
    end

    for slot = 0, DoorSlot.NUM_DOOR_SLOTS - 1 do
        local door = room:GetDoor(slot)
        if door then
            local target = door.TargetRoomIndex
            if target >= 0 then
                local target_room = level:GetRoomByIdx(target)
                if target_room.Data then target = target_room.SafeGridIndex end
            end
            doors[#doors + 1] = string.format("%.1f,%.1f,%d,%d,%d,%d",
                door.Position.X, door.Position.Y, bit(door:IsOpen()), door.TargetRoomType, target, bit(door:IsLocked()))
        end
    end

    for _, entity in ipairs(Isaac.GetRoomEntities()) do
        local ep, ev = entity.Position, entity.Velocity
        if not entity:IsDead() and (is_hostile(entity) or
            (entity:IsBoss() and not entity:HasEntityFlags(EntityFlag.FLAG_FRIENDLY))) then
            local vulnerable = entity:IsVulnerableEnemy()
            local los = room:CheckLine(pos, ep, 3) -- Projectile line of sight ignores pits.
            enemies[#enemies + 1] = string.format("%.1f,%.1f,%.2f,%.2f,%.1f,%d,%.1f,%d",
                ep.X, ep.Y, ev.X, ev.Y, entity.HitPoints, bit(los), entity.Size, bit(vulnerable))
        end
        if entity.Type == EntityType.ENTITY_PROJECTILE and not entity:IsDead() then
            projectiles[#projectiles + 1] = string.format("%.1f,%.1f,%.2f,%.2f,%.1f",
                ep.X, ep.Y, ev.X, ev.Y, entity.Size)
        elseif entity.Type == EntityType.ENTITY_FIREPLACE and not entity:IsDead() then
            add_position(objects, ep, entity.Size, 3) -- Breakable and hazardous.
        elseif entity.Type == EntityType.ENTITY_PICKUP then
            local pickup = entity:ToPickup()
            local can_collect = entity.Variant ~= PickupVariant.PICKUP_HEART or can_collect_heart(player, entity.SubType)
            if can_collect and not pickup:IsShopItem() and entity.SubType > 0 then
                pickups[#pickups + 1] = string.format("%.1f,%.1f,%d,%d,%d",
                    ep.X, ep.Y, entity.Variant, entity.SubType, entity.InitSeed)
            end
        end
    end

    local can_descend = room_type == RoomType.ROOM_BOSS and room:IsClear() and
        ((level:GetCurses() & LevelCurse.CURSE_OF_LABYRINTH) == 0 or room:IsCurrentRoomLastBoss())
    for index = 0, room:GetGridSize() - 1 do
        local grid = room:GetGridEntity(index)
        if grid then
            local kind, radius = nil, 20
            local grid_type = grid:GetType()
            if grid_type == GridEntityType.GRID_POOP and grid.State < 1000 then
                kind = grid:GetVariant() == 1 and 3 or 1 -- Red poop can hurt Isaac.
            elseif grid_type == GridEntityType.GRID_TNT and grid.State < 4 then
                kind = 1
            elseif grid_type == GridEntityType.GRID_SPIKES or grid_type == GridEntityType.GRID_SPIKES_ONOFF
                or grid_type == GridEntityType.GRID_ROCK_SPIKED then
                kind = 2
            elseif grid_type == GridEntityType.GRID_PRESSURE_PLATE and grid.State == 0 then
                kind = 4
            elseif grid_type == GridEntityType.GRID_TRAPDOOR and can_descend then
                kind = 5
            end
            if kind then add_position(objects, room:GetGridPosition(index), radius, kind) end
        end
    end

    return {
        "ISAAC5",
        string.format("%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d",
            run, tick, game:GetSeeds():GetStartSeedString(), bit(arena), FRAME_REPEAT,
            outcome, floor, level:GetStage(), level:GetStageType(), room_idx, room_type, bit(room:IsClear())),
        string.format("%.1f,%.1f,%.2f,%.2f,%d,%d,%.1f,%d,%d,%d,%.2f,%.2f,%.2f,%.2f",
            pos.X, pos.Y, vel.X, vel.Y, health(player),
            math.max(1, player:GetEffectiveMaxHearts() + player:GetSoulHearts() + player:GetBoneHearts()),
            player.Size, player:GetNumKeys(), bit(player:HasGoldenKey()), bit(player.CanFly),
            player.Damage, player.MaxFireDelay, player.ShotSpeed, player.TearRange),
        string.format("%.1f,%.1f,%.1f,%.1f", tl.X, tl.Y, br.X, br.Y),
        table.concat(sensors, ","), table.concat(enemies, ";"), table.concat(projectiles, ";"),
        table.concat(doors, ";"), table.concat(pickups, ";"), table.concat(objects, ";"),
        table.concat(events, ","), tostring(room:GetBossID())
    }
end

local function disconnect()
    if tcp then tcp:close() end
    tcp = nil
    action = {0, 0, 0, 0}
    next_connect = tick + 30
end

local function exchange()
    local ok, packet = pcall(serialize)
    if ok then
        last_packet = packet
    elseif outcome ~= 0 and last_packet then
        -- An ending can tear down the room before this callback runs. Preserve
        -- the latest observation while still delivering the terminal outcome.
        packet = last_packet
        packet[2] = packet[2]:gsub("^([^,]+),[^,]+,([^,]+,[^,]+,[^,]+),[^,]+,",
            "%1," .. tick .. ",%2," .. outcome .. ",", 1)
        packet[11] = table.concat(events, ",")
    else
        Isaac.ConsoleOutput("[IsaacRL] State packet failed: " .. tostring(packet) .. "\n")
        disconnect()
        return
    end
    if not tcp:send(table.concat(packet, "|") .. "\n") then
        disconnect()
        return
    end
    clear_events()
    local reply = tcp:receive("*l")
    if not reply then
        disconnect()
        return
    end

    local seed = reply:match("^RESET ([A-Z0-9][A-Z0-9][A-Z0-9][A-Z0-9] [A-Z0-9][A-Z0-9][A-Z0-9][A-Z0-9])$")
    if reply == "RESET" or seed then
        action = {0, 0, 0, 0}
        reset_command = seed and ("seed " .. seed) or "restart"
        next_reset = 0
        return
    end
    local mx, my, sx, sy = reply:match("^([^,]+),([^,]+),([^,]+),([^,]+)$")
    if not (tonumber(mx) and tonumber(my) and tonumber(sx) and tonumber(sy)) then
        disconnect()
        return
    end
    action = {tonumber(mx), tonumber(my), tonumber(sx), tonumber(sy)}
    next_packet = tick + FRAME_REPEAT
end

function IsaacRL:on_new_level()
    floor = floor + 1
    cleared = {}
end

function IsaacRL:on_clear()
    if not tcp or reset_command or outcome ~= 0 then return end
    local game = Game()
    local idx = game:GetLevel():GetCurrentRoomDesc().SafeGridIndex
    if not cleared[idx] then
        cleared[idx] = true
        events[7] = events[7] + 1
        if game:GetRoom():GetType() == RoomType.ROOM_BOSS then events[8] = events[8] + 1 end
    end
end

function IsaacRL:on_game_started(continued)
    run = run + 1
    tick, next_packet, next_connect, floor, outcome = 0, 0, 0, 0, 0
    reset_command, arena_room, last_packet = nil, nil, nil
    cleared, pending_damage = {}, {}
    last_items, last_keys, last_active = nil, nil, nil
    action = {0, 0, 0, 0}
    clear_events()
    prepare_arena = tcp ~= nil and arena
    if tcp and continued then
        reset_command, next_reset = "restart", 0
    end
end

function IsaacRL:on_game_end(game_over)
    if not tcp or reset_command or outcome ~= 0 then return end
    outcome = game_over and 1 or 2
    local player, room = Isaac.GetPlayer(0), Game():GetRoom()
    if player and room then collect_events(player, room) end
    exchange()
end

local function start_arena(player)
    local game = Game()
    local rooms = game:GetLevel():GetRooms()
    for i = 0, rooms.Size - 1 do
        local desc = rooms:Get(i)
        if desc.Data and desc.Data.Type == RoomType.ROOM_BOSS then
            arena_room = desc.SafeGridIndex
            -- The generated floor supplies the boss. Mix starting health and a
            -- modest tears upgrade without awarding it as an acquired item.
            local build = game:GetSeeds():GetStartSeed() % 4
            if build % 2 == 1 and player:GetHearts() > 2 then player:AddHearts(-2) end
            if build >= 2 then player:AddCollectible(CollectibleType.COLLECTIBLE_SAD_ONION, 0, false) end
            last_items, last_keys, last_active = nil, nil, nil
            game:StartRoomTransition(arena_room, Direction.NO_DIRECTION, RoomTransitionAnim.FADE)
            return
        end
    end
    Isaac.ConsoleOutput("[IsaacRL] No first-floor boss room for arena\n")
    disconnect()
end

local function connect()
    tcp = socket.tcp()
    if not tcp then
        next_connect = tick + 30
        return false
    end
    tcp:settimeout(0.1)
    if not tcp:connect(HOST, port) then
        disconnect()
        return false
    end
    -- Keep training clients parked while a separate client runs evaluation.
    -- Closing the trainer socket releases the waiting game immediately.
    tcp:settimeout(nil)
    tcp:setoption("tcp-nodelay", true)
    next_packet = tick
    return true
end

function IsaacRL:on_render()
    local frame = Isaac.GetFrameCount()
    if reset_command and frame >= next_reset then
        -- Execute after the game-end or update callback has returned. Retry if
        -- Isaac is still in a transition and cannot accept the first command.
        next_reset = frame + 120
        Isaac.ExecuteCommand(reset_command)
    elseif outcome ~= 0 and not tcp and not reset_command and frame >= next_render_connect then
        next_render_connect = frame + 60
        if connect() then exchange() end
    end
end

function IsaacRL:on_update()
    tick = tick + 1
    if reset_command or outcome ~= 0 then return end
    if not tcp and (tick < next_connect or not connect()) then return end

    local game = Game()
    local room, player = game:GetRoom(), Isaac.GetPlayer(0)
    if prepare_arena then
        prepare_arena = false
        start_arena(player)
        return
    end
    if arena_room and game:GetLevel():GetCurrentRoomDesc().SafeGridIndex ~= arena_room then return end
    collect_events(player, room)
    if tick >= next_packet then exchange() end
end

local button_axes = {
    [ButtonAction.ACTION_LEFT] = {1, -1}, [ButtonAction.ACTION_RIGHT] = {1, 1},
    [ButtonAction.ACTION_UP] = {2, -1}, [ButtonAction.ACTION_DOWN] = {2, 1},
    [ButtonAction.ACTION_SHOOTLEFT] = {3, -1}, [ButtonAction.ACTION_SHOOTRIGHT] = {3, 1},
    [ButtonAction.ACTION_SHOOTUP] = {4, -1}, [ButtonAction.ACTION_SHOOTDOWN] = {4, 1}
}
function IsaacRL:on_input(entity, hook, button)
    if not tcp then return end
    local value
    if button == ButtonAction.ACTION_MENUCONFIRM then
        local room = Game():GetRoom()
        if room:GetType() == RoomType.ROOM_BOSS and not room:IsClear() and room:GetFrameCount() < 12 then
            value = Game():GetFrameCount() % 2 == 0 and 1 or 0
        end
    elseif button == ButtonAction.ACTION_JOINMULTIPLAYER then
        value = 0
    elseif entity and entity.Type == EntityType.ENTITY_PLAYER and button_axes[button] then
        local axis = button_axes[button]
        value = math.max(0, action[axis[1]] * axis[2])
    end
    if value == nil then return end
    if hook == InputHook.GET_ACTION_VALUE then return value end
    if hook == InputHook.IS_ACTION_PRESSED or hook == InputHook.IS_ACTION_TRIGGERED then return value > 0.5 end
end

IsaacRL:AddCallback(ModCallbacks.MC_POST_GAME_STARTED, IsaacRL.on_game_started)
IsaacRL:AddCallback(ModCallbacks.MC_POST_GAME_END, IsaacRL.on_game_end)
IsaacRL:AddCallback(ModCallbacks.MC_POST_NEW_LEVEL, IsaacRL.on_new_level)
IsaacRL:AddCallback(ModCallbacks.MC_PRE_SPAWN_CLEAN_AWARD, IsaacRL.on_clear)
IsaacRL:AddCallback(ModCallbacks.MC_ENTITY_TAKE_DMG, IsaacRL.on_damage)
IsaacRL:AddCallback(ModCallbacks.MC_POST_ENTITY_KILL, IsaacRL.on_entity_kill)
IsaacRL:AddCallback(ModCallbacks.MC_POST_RENDER, IsaacRL.on_render)
IsaacRL:AddCallback(ModCallbacks.MC_POST_UPDATE, IsaacRL.on_update)
IsaacRL:AddCallback(ModCallbacks.MC_INPUT_ACTION, IsaacRL.on_input)
