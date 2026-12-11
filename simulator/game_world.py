"""Four short games. Coordinates are logical tiles; frame zero precedes all input."""
import math

GAMES=('cloister','freight','garden','ferry')
ARMS=('a','b','idle')
NFRAMES,FPS,PAD,BEAT=158,24,4,15
MOVE={'left':(-1,0),'right':(1,0),'up':(0,-1),'down':(0,1)}
RULES={
 'cloister':('铃落地后，巡游者走向铃声。','铃落地后，巡游者远离铃声。'),
 'freight':('在磁座使用磁铁，将铁箱拉向玩家所在一侧。','在磁座使用磁铁，将铁箱推到玩家对面一侧。'),
 'garden':('操作水阀，水流进入手柄指向的花畦。','操作水阀，水流进入与手柄指向相反的花畦。'),
 'ferry':('操作旗杆，渡船驶向升旗一侧的泊位。','操作旗杆，渡船驶向升旗对面的泊位。')}
AFTER={
 'cloister':'巡游者踩住紫石踏板才会打开栅门，玩家随后可以穿门出庭院。',
 'freight':'铁箱抵达紫色装货区才会启动输送带；走到控制台按交互键才能发货。',
 'garden':'水流抵达有幼苗的花畦会让它开花；靠近后使用剪刀才能采下花。',
 'ferry':'船靠在玩家所在的泊位时按交互键才能登船，随后渡船载人离岸。'}
NAME={'cloister':'回廊投铃','freight':'仓库磁运','garden':'温室分水','ferry':'码头摆渡'}


def mix(a,b,t):
    u=max(0.,min(1.,t));return tuple(round(x+(y-x)*u,4) for x,y in zip(a,b))


def route(a,b,horizontal):
    dx,dy=b[0]-a[0],b[1]-a[1]
    h=['right' if dx>=0 else 'left']*abs(dx);v=['down' if dy>=0 else 'up']*abs(dy)
    return h+v if horizontal else v+h


def dist(a,b):return math.hypot(a[0]-b[0],a[1]-b[1])


def layout(game,n):
    if game not in GAMES or not 0<=n<27:raise ValueError((game,n))
    family=n%9; mirror=(n//3+n%3)%2==1
    # The switch, goal, approach direction, delay, orientation and tile appearance vary by layout.
    switch=(2,4) if family%3!=2 else (3,4)
    if game=='garden':switch=(3+family%2,4)
    initial=[(switch[0]-1,5),(switch[0]+1,5),(switch[0]-1,3)][family//3]
    target=2 if (n//3)%2==0 else 6
    goal={'cloister':(6,4),'freight':(5,4),'garden':(target,3),'ferry':(2,3)}[game]
    start_moves=route(initial,switch,n%2==0)
    if n//9==1:start_moves.insert(0,'wait')
    if n//9==2:start_moves.append('wait')
    controls=start_moves+['use_item' if game in ('cloister','freight') else 'interact']
    primary=len(controls)-1
    controls+=route(switch,goal,n//3%2==0)
    # Resolve the world response before issuing the last decision. Players can arrive early.
    tail_start=8 if game=='garden' else 9
    while len(controls)<tail_start:controls.append('wait')
    if game=='cloister':
        # The last right input is the actual gate-crossing attempt.
        move_indices=[i for i in range(primary+1,len(controls)) if controls[i] in MOVE]
        last=move_indices[-1];controls[last]='wait';controls.append('right')
    else:controls.append('use_item' if game=='garden' else 'interact')
    if game=='garden':controls.append('down')
    assert len(controls)==10
    return dict(game=game,variant=n,mirror=mirror,switch=switch,initial=initial,receiver=target,
                goal=goal,primary=primary,secondary=tail_start,commands=controls,
                offset_x=((n%3)-1)*.022,offset_y=((n//3%3)-1)*.023)


def xy(point,L):
    x,y=point
    x=.115+.122*(x-1); y=.21+.148*(y-1)
    return (round((1-x if L['mirror'] else x)+L['offset_x'],5),round(y+L['offset_y'],5))


def shot(game,n,arm,*,spec=None,commands=None,rule_mode=None):
    L=layout(game,n) if spec is None else spec
    controls=list(L['commands'] if commands is None else commands)
    mode=(n%2)^(arm=='b') if rule_mode is None else rule_mode
    if arm=='idle' and commands is None:controls[L['primary']]='wait'
    beats=len(controls)
    frame_count=PAD+BEAT*beats+4
    player=L['initial']; moving_start=player; moving_end=player
    state={'active':False,'arrived':False,'powered':False,'reward':False,'won':False}
    events=[];frames=[];steps=[];activate=None;take=None;direction=2 if mode==0 else 6
    item=(4,2);actor=(4,2);arm_id=f'{game}-{n:02d}-{arm}'
    def emit(frame,rule,kind,entity):
        events.append(dict(frame=frame,step=min(beats,max(1,(frame-PAD)//BEAT+1)),rule=rule,kind=kind,entity=entity))
    at=L['receiver']
    audit_rules=['primary','arrival','enable','finish','completion']
    for f in range(frame_count):
        clock=f-PAD
        if 0<=clock<beats*BEAT and clock%BEAT==0:
            t=clock//BEAT; action=controls[t]
            facing=({'left':'right','right':'left'}.get(action,action) if L['mirror'] else action)
            before=dict(at_switch=dist(player,L['switch'])<.02,adjacent_to_goal=dist(player,L['goal'])<1.01,
                        **state)
            steps.append(dict(step=t+1,frames=[f,frame_count-1 if t+1==beats else f+BEAT-1],
                              action={'move':facing if action in MOVE else 'stay','button':action if action in ('use_item','interact') else 'none'},
                              before=before))
            moving_start=player;moving_end=player
            if action in MOVE and not (game=='ferry' and state['won']):
                dx,dy=MOVE[action];p=(player[0]+dx,player[1]+dy)
                if not (game=='cloister' and p==L['goal'] and not state['powered']):moving_end=p
            expected='use_item' if game in ('cloister','freight') else 'interact'
            if before['at_switch'] and action==expected and not state['active']:
                activate=f; state['active']=True
                emit(f,'primary',{'cloister':'bell_released','freight':'magnet_energized','garden':'valve_turned','ferry':'flag_raised'}[game],'player')
            if take is None and game!='cloister':
                required='use_item' if game=='garden' else 'interact'
                destination=(direction,3) if game=='ferry' else L['goal']
                if action==required and dist(player,destination)<.02 and state['powered']:
                    take=f;state['reward']=True
                    emit(f,'finish',{'freight':'dispatch_started','garden':'flower_picked','ferry':'player_boarded'}[game],'player')
                    if game=='garden':state['won']=True
        if 0<=clock<beats*BEAT:
            player=mix(moving_start,moving_end,(clock%BEAT+1)/BEAT)
        dt=-1 if activate is None else f-activate
        if game=='cloister':
            if dt<0:item=(player[0]+.18,player[1]-.24)
            else:
                item=mix((L['switch'][0]+.18,L['switch'][1]-.24),(1.65,2.16),dt/14)
                item=(item[0],round(item[1]-.52*math.sin(math.pi*min(dt/14,1)),4))
            actor=mix((4,2),(direction,2),(dt-14)/28) if dt>=14 else (4+.065*math.sin(f*.12),2)
            if dt==14:emit(f,'arrival','bell_landed_guard_turns_'+('toward' if mode==0 else 'away'),'guard')
            if dt==42:
                state['arrived']=True
                if dist(actor,(at,2))<.05:state['powered']=True;emit(f,'enable','guard_on_plate_gate_opens','gate')
            if not state['won'] and state['powered'] and dist(player,L['goal'])<.04:
                state['won']=True;state['reward']=True;emit(f,'completion','player_crossed_exit','player')
        elif game=='freight':
            item=mix((4,2),(direction,2),(dt-5)/33) if dt>=5 else (4,2)
            if dt==5:emit(f,'arrival','crate_starts_'+('moving_toward' if mode==0 else 'moving_away'),'crate')
            if dt==38:
                state['arrived']=True
                if dist(item,(at,2))<.05:state['powered']=True;emit(f,'enable','crate_on_loading_bay_belt_armed','belt')
            if take is not None:
                item=mix((at,2),(at,.70),(f-take)/14)
                if f==take+14:state['won']=True;emit(f,'completion','crate_delivered','crate')
        elif game=='garden':
            origin=(4,2.75)
            if dt<4:item=origin
            elif dt<=14:item=mix(origin,(4,2),(dt-4)/10)
            else:item=mix((4,2),(direction,2),(dt-14)/22)
            if dt==4:emit(f,'arrival','water_routed_'+('toward_handle' if mode==0 else 'opposite_handle'),'water')
            if dt==36:
                state['arrived']=True
                if dist(item,(at,2))<.05:state['powered']=True;emit(f,'enable','seedling_blooms','plant')
        else:
            item=mix((4.1,1.55),(direction,2.25),(dt-4)/37) if dt>=4 else (4.1,1.55)
            if dt==4:emit(f,'arrival','ferry_steers_'+('to_flag' if mode==0 else 'opposite_flag'),'boat')
            if dt==41:
                state['arrived']=True
            if state['arrived'] and not state['powered'] and dist(player,(direction,3))<.02:
                state['powered']=True;emit(f,'enable','ferry_docked_at_player_berth','boat')
            if take is not None:
                outbound=3.18 if direction==2 else 4.82
                item=mix((direction,2.25),(outbound,1.12),(f-take)/17)
                player=mix((direction,3),(item[0],item[1]-.13),min(1,(f-take)/6))
                if f==take+17:state['won']=True;emit(f,'completion','player_sails_away','boat')
        frames.append(dict(f=f,p=xy(player,L),q=xy(item,L),npc=xy(actor,L) if game=='cloister' else None,
                           phase=dt,after_take=(-1 if take is None else f-take),**state))
    for s in steps:
        s_events=[e for e in events if e['step']==s['step']]
        s['triggered']={r:any(e['rule']==r for e in s_events) for r in audit_rules}
        s['events']=s_events
    return dict(id=arm_id,group=f'{game}-{n:02d}',game=game,arm=arm,layout=L,rule_mode=int(mode),
                rules=[RULES[game][mode],AFTER[game]],steps=steps,frames=frames,events=events)
